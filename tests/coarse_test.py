"""Offline CPU checks for the TRELLIS.2 / Pixal3D worker. No weights required."""
import ast
import io
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "workers"))
import coarse_worker as worker

try:
    import torch
    import torch.nn.functional as F
    import safetensors.torch
    import scipy
except ModuleNotFoundError:
    torch = None
else:
    import coarse_decode as decode
    import coarse_flow as flow
    import coarse_vision as vision
    import coarse_winding as winding


class JobTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        self.inputs = [root / f"{name}.png" for name in ("front", "left", "back", "right")]
        for view in self.inputs:
            img = Image.new("RGBA", (64, 64), (0, 255, 0, 0))
            img.paste((255, 0, 0, 255), (17, 4, 37, 44))
            img.save(view)
        self.cfg = dict(comfy_root=root, image=self.inputs[0], out=root / "coarse.npz", engine="trellis2")

    def test_defaults(self):
        single = worker.read_options(self.cfg)
        multi = worker.read_options(dict(self.cfg, engine="pixal3d", views=self.inputs))
        keys = ("resolution", "structure_steps", "shape_steps", "upsample_steps", "structure_seed", "seed")
        self.assertEqual([single[k] for k in keys], [1024, 20, 15, 15, 56, 42])
        self.assertEqual([multi[k] for k in keys], [1536, 30, 20, 12, 56, 42])
        self.assertEqual(multi["views"], self.inputs)
        self.assertEqual(single["views"], [self.inputs[0]])
        self.assertEqual(worker.read_options(dict(self.cfg, resolution=512))["resolution"], 512)

    def test_bad_job(self):
        for change in (dict(resolution=513), dict(resolution=True), dict(engine="bad"),
                       dict(engine="pixal3d", views=self.inputs[:3]),
                       dict(engine="pixal3d", views=self.inputs[::-1]),
                       dict(seed=-1), dict(structure_steps=0), dict(fov=float("nan")), dict(out="test.npy")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                worker.read_options(dict(self.cfg, **change))

    def test_save_types_and_progress(self):
        worker.save_mesh(self.cfg["out"], np.eye(3), np.array([[0, 1, 2]]))
        with np.load(self.cfg["out"], allow_pickle=False) as mesh:
            self.assertEqual(mesh["vertices"].dtype, np.float32)
            self.assertEqual(mesh["faces"].dtype, np.int32)
        out = io.StringIO()
        with redirect_stdout(out):
            worker.progress(0.125, "test")
        self.assertEqual(out.getvalue(), "COARSE_PROGRESS 0.1250 test\n")

    def test_worker_has_no_graph_imports(self):
        for path in Path(worker.__file__).parent.glob("coarse_*.py"):
            source = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(source):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    self.assertNotIn(name.split(".")[0], {"comfy", "comfy_extras", "comfy_api", "nodes", "execution"})

    @unittest.skipIf(torch is None, "Requires the worker Python")
    def test_padded_mask_crop(self):
        composite = np.array(vision.crop(self.inputs[0]))
        self.assertEqual(composite.shape, (1024, 1024, 3))
        self.assertFalse(composite[..., 1:].any())
        self.assertTrue((composite[512, 512] == [255, 0, 0]).all())
        self.assertEqual(composite.max(axis=(1, 2))[0], 0)
        Image.new("RGBA", (32, 32)).save(self.inputs[0])
        with self.assertRaisesRegex(ValueError, "Empty foreground"):
            vision.crop(self.inputs[0])


@unittest.skipIf(torch is None, "Requires Torch and safetensors in the worker Python")
class ModelTests(unittest.TestCase):
    def test_rig(self):
        # A forward-pointing nose faces left from the +X camera, right from -X.
        coords = torch.tensor([[1, 1, 2], [2, 1, 1], [1, 2, 1]])
        front, left, back, right = [vision.camera_grid(coords, 3, 20, i, 512) for i in range(4)]
        self.assertLess(left[0, 0], 0)
        self.assertGreater(right[0, 0], 0)
        self.assertGreater(front[1, 0], 0)
        self.assertLess(back[1, 0], 0)
        self.assertLess(front[2, 1], 0)
        self.assertAlmostEqual(front[1, 0].item(), 1 / 1.1 + 1 / 512, places=5)

    def test_neighborhood(self):
        generator = torch.Generator().manual_seed(10)
        q = torch.randn((1, 256, 6, 6), generator=generator)
        k = F.avg_pool2d(q, 2)
        v = torch.randn((1, 1024, 3, 3), generator=generator)
        actual = vision.neighborhood(q, k, v).view(4, 256, 6, 6)
        for row, col in ((0, 0), (1, 5), (2, 3), (5, 4)):
            windows = []
            for src in (k, v):
                padded = F.pad(src, (4, 4, 4, 4))
                windows.append(padded[..., row // 2:row // 2 + 9, col // 2:col // 2 + 9].reshape(4, -1, 81))
            scores = torch.bmm(q[0, :, row, col].view(4, 1, 64), windows[0]).div(8).softmax(-1)
            reference = torch.bmm(windows[1], scores.transpose(1, 2)).squeeze(-1)
            torch.testing.assert_close(actual[:, :, row, col], reference)

    def test_schedule(self):
        for stage, steps in (("structure_model", 30), ("img2shape_512", 20), ("img2shape", 12)):
            schedule = flow.schedule(steps, stage)
            self.assertEqual(len(schedule), steps + 1)
            self.assertEqual(float(schedule[0]), 1)
            self.assertEqual(float(schedule[-1]), 0)
            self.assertTrue((schedule[:-1] > schedule[1:]).all())
        self.assertAlmostEqual(flow.schedule(20, "structure_model")[-2].item(), 25 / 1024, places=6)
        self.assertAlmostEqual(flow.schedule(12, "img2shape")[-2].item(), flow.shifted(0.084, 3), places=6)

    def test_guidance_cutoff_and_seed(self):
        calls = []

        class Velocity:
            projected = False

            def __call__(self, x, sigma, context, projection):
                calls.append(float(context[0, 0]))
                return torch.full_like(x, 2 * context[0, 0])

        coords = torch.arange(15).reshape(5, 3)
        params = ("test", "img2shape_512", coords, torch.ones(1, 1024), None, torch.float32, 42, 15)
        progress = []
        with patch.object(flow, "Flow", return_value=Velocity()), redirect_stdout(io.StringIO()):
            latent = flow.sample(*params, lambda i, n: progress.append(i))
        expected = torch.randn((32, 5), generator=torch.Generator().manual_seed(42)).T
        schedule = flow.schedule(15, "img2shape_512")
        expected_calls = []
        for sigma, next_sigma in zip(schedule, schedule[1:]):
            guided = sigma > flow.shifted(1 - 0.769, 3)
            expected_calls.extend([1, 0] if guided else [1])
            expected = expected + (next_sigma - sigma) * (15 if guided else 2)
        torch.testing.assert_close(latent, expected, atol=1e-4, rtol=1e-4)
        self.assertEqual(calls, expected_calls)
        self.assertEqual(progress, list(range(1, 16)))

    def test_token_guard_before_loading_weights(self):
        with self.assertRaisesRegex(RuntimeError, "COARSE_LIMIT"):
            flow.sample("does-not-exist", "img2shape", torch.empty(22000, 3),
                        None, None, torch.bfloat16, 42, 15, None, free_mib=3000)

    def test_convrot(self):
        h = flow.regular_hadamard("cpu", torch.float32)
        torch.testing.assert_close(h @ h, torch.eye(256))
        torch.testing.assert_close(h.sum(0), torch.ones(256))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.safetensors"
            quant = torch.arange(512).view(2, 256).to(torch.int8)
            scale = torch.tensor([[0.02], [0.03]])
            safetensors.torch.save_file({"active.weight": quant, "active.weight_scale": scale,
                                         "unused.weight": torch.zeros(2)}, path)
            w = flow.weights(path, "active.", "cpu", torch.float32, expand=True)
            self.assertNotIn("unused.weight", w)
            torch.testing.assert_close(w["weight"], (quant.float() @ h) * scale)

    def test_streamed_int8_transform(self):
        layer = flow.Flow.__new__(flow.Flow)
        layer.h = flow.regular_hadamard("cpu", torch.float32)
        layer.use_int_mm = False
        gen = torch.Generator().manual_seed(91)
        x = torch.randn((17, 512), generator=gen)
        weight = torch.randint(-127, 128, (32, 512), generator=gen, dtype=torch.int8)
        scale = torch.rand((32, 1), generator=gen) * 0.001
        bias = torch.randn(32, generator=gen)
        unrotated = (weight.float().reshape(-1, 256) @ layer.h).reshape_as(weight)
        expected = F.linear(x, unrotated * scale, bias)
        actual = layer._quant_linear(x, weight, scale, bias)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        if hasattr(torch, "_int_mm"):
            layer.use_int_mm = True
            quantized = layer._quant_linear(x, weight, scale, bias)
            self.assertLess((quantized - expected).norm() / expected.norm(), 0.02)

    def test_sparse_convolution(self):
        line = torch.arange(3)
        coords = torch.cartesian_prod(line, line, line).int()[::2]
        x = torch.arange(2 * len(coords)).float().view(-1, 2)
        dense = torch.zeros(3, 3, 3, 2)
        dense[tuple(coords.T)] = x
        w = torch.arange(3 * 2 * 27).float().view(3, 3, 3, 3, 2)
        b = torch.arange(3).float()
        ref = F.conv3d(dense.permute(3, 0, 1, 2)[None], w.permute(0, 4, 1, 2, 3), b, padding=1)
        ref = ref[0].permute(1, 2, 3, 0)[tuple(coords.T)]
        index = decode.Index(coords)
        for keep in (False, True):
            actual = index.conv(x, {"test.weight": w, "test.bias": b}, "test", 1024, cache=keep)
            torch.testing.assert_close(actual, ref)

    def test_subdivision_and_quantization(self):
        parent = torch.tensor([[1, 2, 3]], dtype=torch.int32)
        coords, _ = decode.children(parent, torch.ones(1, 8))
        self.assertEqual(coords[[1, 2, 4]].tolist(), [[3, 4, 6], [2, 5, 6], [2, 4, 7]])
        coords = torch.tensor([[0, 4, 511], [0, 4, 511]])
        self.assertEqual(decode.quantize(coords, 1024, True).tolist(), [[0, 1, 63]])
        self.assertEqual(decode.quantize(coords, 1024, False).tolist(), [[0, 0, 63]])

    def test_decoding_budget(self):
        decode._check_subdivision(2203906, 8844254, 128, 2, 4900)
        with self.assertRaisesRegex(RuntimeError, "Lower the base mesh resolution"):
            decode._check_subdivision(2203906, 8844254, 128, 2, 2000)

    def test_streamed_final_subdivision(self):
        gen = torch.Generator().manual_seed(12)
        xyz = torch.cartesian_prod(*([torch.arange(3)] * 3)).int()
        x = torch.randn(len(xyz), 16, generator=gen)
        mask = torch.randn(len(x), 8, generator=gen)
        mask[3:6] = -1  # an entire parent batch can emit no children
        coords, flat = decode.children(xyz, mask)
        index = decode.Index(xyz)
        w = {
            "test.conv1.weight": torch.randn(64, 3, 3, 3, 16, generator=gen),
            "test.conv1.bias": torch.randn(64, generator=gen),
            "test.conv2.weight": torch.randn(8, 3, 3, 3, 8, generator=gen),
            "test.conv2.bias": torch.randn(8, generator=gen),
        }
        output = {"weight": torch.randn(7, 8, generator=gen), "bias": torch.randn(7, generator=gen)}
        # Check the tiled path against the original materialized residual path.
        full = index.conv(x, w, "test.conv1", 2**24)
        expected = F.silu(F.layer_norm(full.view(-1, 8)[flat], (8,), eps=1e-6))
        budget = 3 * 27 * x.shape[1] * x.element_size()
        stream = decode._scatter(index, x, flat, w, "test", budget)
        torch.testing.assert_close(stream, expected)
        skip = x.reshape(-1, 2)[flat]
        index = decode.Index(coords)
        raw = index.conv(expected, w, "test.conv2", 2**24)
        raw = raw + skip.repeat_interleave(4, dim=1)
        expected = F.linear(F.layer_norm(raw, (8,)), output["weight"], output["bias"])
        stream = decode._finish(index, stream, skip, w, "test", budget, output)
        torch.testing.assert_close(stream, expected, rtol=1e-4, atol=1e-5)

    def test_outward_winding(self):
        # A dense closed sphere sampled on a test grid with unsigned intersections.
        line = torch.arange(40)
        points = torch.cartesian_prod(line, line, line).int()
        centered = points.float() - 19.5
        inside = (centered + 0.5).square().sum(-1) < 14 ** 2
        field = torch.zeros((len(points), 7))
        for axis in range(3):
            offset = centered + 0.5
            offset[:, axis] -= 1
            field[:, 3 + axis] = (offset.square().sum(-1) < 14 ** 2) ^ inside
        vertices, faces = decode.mesh(points, field, 40, True)
        # Remove the inactive interior for the orientation proxy.
        active, inv = np.unique(faces.reshape(-1), return_inverse=True)
        v, f = vertices[active], inv.reshape(-1, 3).astype(np.int32)
        before = f.copy()
        winding.orient(v, f)
        np.testing.assert_array_equal(np.sort(f, axis=1), np.sort(before, axis=1))
        a, b, c = v[f].transpose(1, 0, 2)
        volume = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
        self.assertGreater(volume, 0.15)

    def test_quad_and_frames(self):
        coords = torch.tensor([[1, 0, 0], [1, 0, 1], [1, 1, 1], [1, 1, 0]], dtype=torch.int32)
        values = torch.zeros(4, 7)
        values[0, 3] = values[0, 6] = 1
        pixal, f = decode.mesh(coords, values, 2, True)
        trellis, g = decode.mesh(coords, values, 2, False)
        np.testing.assert_array_equal(f, [[0, 1, 2], [0, 2, 3]])
        np.testing.assert_array_equal(f, g)
        np.testing.assert_allclose(trellis, pixal[:, [0, 2, 1]] * [1, 1, -1])


if __name__ == "__main__":
    unittest.main()
