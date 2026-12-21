"""Run with embedded Python -s -B vecshape_test.py [COMFY_ROOT] for CPU tests."""

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ASSETS = None
if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TQDM_DISABLE="1")
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        ASSETS = Path(sys.argv.pop(1)).resolve(strict=True)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    if ASSETS:
        sys.path[:] = [str(ASSETS / "custom_nodes" / "VecShape-ComfyUI-nodes")] + [
            p for p in sys.path if Path(p).resolve() != ASSETS
        ]

import numpy as np
from PIL import Image

import vecshape_worker as worker


class TestVecShape(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image = self.root / "input.png"
        self.out = self.root / "coarse.npz"

    def test_center_and_rgb(self):
        image = Image.new("RGBA", (8, 7), (0, 0, 0, 0))
        image.paste((255, 0, 0, 255), (1, 1, 5, 3))
        image.putpixel((4, 2), (0, 0, 255, 128))
        image.save(self.image)
        square = worker.prepare_image(self.image, 4)
        self.assertEqual(square.size, (4, 4))
        self.assertEqual(square.getpixel((1, 0)), (255, 255, 255))
        self.assertEqual(square.getpixel((0, 1)), (255, 0, 0))
        self.assertEqual(square.getpixel((3, 2)), (127, 127, 255))
        self.assertEqual(square.getpixel((1, 3)), (255, 255, 255))

    def test_empty_mask(self):
        Image.new("RGBA", (32, 32)).save(self.image)
        with self.assertRaisesRegex(ValueError, "transparent"):
            worker.prepare_image(self.image, 16)

    def test_settings(self):
        config = dict(comfy_root=self.root, dino_path=self.root / "dino", image=self.image, out=self.out)
        for filename in ("input.png", "custom_nodes/VecShape-ComfyUI-nodes/vecshape/__init__.py",
                         "models/VecShape_int8/model_index.json", "dino/config.json", "dino/model.safetensors"):
            path = self.root / filename
            path.parent.mkdir(exist_ok=True, parents=True)
            path.touch()
        defaults = worker.read_options(config)
        self.assertEqual(defaults["steps"], 50)
        self.assertEqual(defaults["latents"], 4096)
        self.assertEqual(defaults["chunk_size"], 32768)
        self.assertEqual(defaults["resolution"], 512)
        self.assertFalse(defaults["lean"])
        self.assertTrue(worker.read_options(config | {"lean": True})["lean"])
        for override in ({"guidance": float("nan")}, {"steps": 1}, {"latents": -1},
                         {"resolution": 250}, {"seed": True}, {"out": self.image}, {"lean": "true"}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                worker.read_options(config | override)

    def test_axes_winding_and_atomic_save(self):
        vertices = np.array([[0, 0, 0], [0.75, 0, 0], [0, 0.5, 0], [0, 0, 0.25]])
        faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        mesh = SimpleNamespace(vertices=vertices, faces=faces)
        worker.save_mesh(self.out, mesh)
        saved = self.out.read_bytes()
        with np.load(self.out, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["vertices"], vertices)
            np.testing.assert_array_equal(data["faces"], faces)
            self.assertEqual(data["vertices"].dtype, np.float32)
            self.assertEqual(data["faces"].dtype, np.int32)
        mesh.faces[3, 0] = 20
        with self.assertRaisesRegex(ValueError, "triangles"):
            worker.save_mesh(self.out, mesh)
        mesh.vertices[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "vertices"):
            worker.save_mesh(self.out, mesh)
        self.assertEqual(self.out.read_bytes(), saved)

    @unittest.skipUnless(ASSETS, "Pass COMFY_ROOT to test the installed VecShape package")
    def test_lean_matches_batched_sampling(self):
        import torch
        from vecshape.models import VecSetDiT
        from vecshape.models.quant import quantize_linears
        from vecshape.schedulers import sample_velocity

        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = VecSetDiT(latent_dim=4, width=16, context_width=8, heads=2, depth=3, mlp_ratio=2)
        model.eval().requires_grad_(False)
        quantize_linears(model, [f"layers.{i}.ff.{j}" for i in range(3) for j in (0, 2)])
        noise, cond = torch.randn(1, 8, 4), torch.randn(2, 6, 8)
        cond[1] = 0
        args = dict(steps=50, guidance_scale=5.0, training_timesteps=1000)
        with torch.no_grad():
            self.assertEqual(worker.place_transformer(model, "cpu", False), 0)
            baseline = sample_velocity(model, noise, cond, **args)
            streamed = worker.place_transformer(model, "cpu", True)
            self.assertEqual(streamed, 3 * 2 * 16 * 32)
            trial = sample_velocity(model, noise, cond, **args)
        self.assertTrue(torch.isfinite(baseline).all())
        torch.testing.assert_close(trial, baseline, rtol=0, atol=0)

    @unittest.skipUnless(ASSETS, "Pass COMFY_ROOT to test the installed VecShape package")
    def test_lean_stages_and_restores_weights(self):
        import torch
        from vecshape.models import VecSetDiT
        from vecshape.models.quant import quantize_linears

        model = VecSetDiT(latent_dim=4, width=16, context_width=8, heads=2, depth=3, mlp_ratio=2)
        quantize_linears(model, ["layers.0.ff.0"])
        linear = model.layers[0].ff[0]
        original = linear.weight
        # A meta destination tests cross-device placement with no GPU allocation.
        worker.place_transformer(model, "meta", True)
        self.assertIs(linear.weight, original)
        self.assertEqual(linear.weight_scale.device.type, "meta")
        seen = []

        def interrupt(layer, inputs):
            seen.append(layer.weight.device.type)
            raise RuntimeError("interrupted")

        handle = linear.register_forward_pre_hook(interrupt)
        sample = torch.empty((1, 16), device="meta")
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            linear(sample)
        self.assertEqual(seen, ["meta"])
        self.assertIs(linear.weight, original)
        handle.remove()
        self.assertEqual(linear(sample).shape, (1, 32))
        self.assertIs(linear.weight, original)
        self.assertFalse(torch.cuda.is_initialized())

    @unittest.skipUnless(ASSETS, "Pass COMFY_ROOT to test the installed VecShape package")
    def test_installed_surface_extractor(self):
        # Exercise the actual decoder grid and marching cubes on an asymmetric
        # ellipsoid. Wrong units, axis order, or winding will fail independently.
        import torch
        from vecshape.utils.mesh import SurfaceGrid

        torch.set_num_threads(1)
        grid = SurfaceGrid(resolution=64, min_resolution=16, query_budget=2048)
        radii = torch.tensor([0.31, 0.68, 0.49])

        def field(coords, features, chunk_size):
            return 100 * (1 - ((coords / radii) ** 2).sum(-1))

        mesh = grid.extract(grid.sample(field, torch.ones(1)))
        worker.save_mesh(self.out, mesh)
        with np.load(self.out, allow_pickle=False) as data:
            vertices, faces = data["vertices"], data["faces"]
        np.testing.assert_allclose(np.max(np.abs(vertices), axis=0), radii.numpy(), atol=0.02)
        a, b, c = np.transpose(vertices[faces], (1, 0, 2))
        volume = (a * np.cross(b, c)).sum() / 6
        expected = 4 / 3 * np.pi * np.prod(radii.numpy())
        np.testing.assert_allclose(volume, expected, rtol=0.05)
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(any(key.startswith("comfy") for key in sys.modules))


if __name__ == "__main__":
    unittest.main()
