"""Offline CPU integration test. Run with .runtime/Scripts/python.exe -I -B refine_test.py COMFY_ROOT."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image

if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import refine_worker as adapter


@unittest.skipUnless(__name__ == "__main__", "Run explicitly with the isolated Direct3D runtime and local assets")
class Direct3DTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.root = ASSETS / "custom_nodes" / adapter.PACK
        self.job = dict(
            comfy_root=str(ASSETS), image=str(self.work / "cutout.png"),
            mesh=str(self.work / "coarse.npz"), out=str(self.work / "refined.npz"),
        )
        im = Image.new("RGBA", (20, 20))
        im.paste((89, 140, 200, 255), (2, 3, 15, 15))
        im.save(self.job["image"])
        # Asymmetry catches any axis permutations, sign or winding changes.
        self.v = np.array([[-0.2, 0, 0], [0, 1, 0], [0, 0, 0.4], [0.5, -0.7, 0.32]], np.float32)
        self.f = np.array([[0, 1, 2], [2, 3, 0], [1, 3, 2], [0, 3, 1]], np.int32)
        np.savez(self.job["mesh"], vertices=self.v, faces=self.f)

    def test_installed_worker_and_asymmetric_geometry(self):
        def cpu_handoff(root, config):
            self.assertEqual(config["stages"], [512, 1024, 1536])
            self.assertEqual(config["stage_steps"], {"512": 8, "1024": 8, "1536": 8})
            self.assertEqual(config["max_tokens"], 80_000)
            self.assertEqual(config["weights"], "w8g32")
            self.assertFalse(config["weight_files"])
            self.assertEqual(os.environ["STUDIO_VRAM_CAP_GB"], "5.40")
            self.assertEqual(config["surface_extraction"], "marching_cubes")
            self.assertEqual((config["sdf_smooth"], config["taubin_iters"]), (0, 0))
            self.assertEqual((config["guidance_mode"], config["fdg_high_scale"]), ("fdg", 5.5))
            sys.path[:0] = [str(root), str(root / "vendor" / "Direct3D-V3")]
            import torch
            from coarse_input import upload_coarse
            from direct3d.pipeline import Direct3DV3Pipeline
            from direct3d.utils.mesh import export_mesh
            from safetensors import safe_open

            pipe = Direct3DV3Pipeline(
                config["model"], image_encoder=config["image_encoder"], torch_dtype=torch.float16,
                revision=None, local_files_only=True, stages=(),
            )
            for key, path in pipe._read_config("model_index.json").items():
                actual = pipe._read_config(path + "/config.json")
                self.assertEqual(f"shape_transformers_{actual['resolution']}", key)
                for field, expected in adapter._stage_config(actual["resolution"]).items():
                    self.assertEqual(actual[field], expected)
                with safe_open(Path(path) / "model.safetensors", framework="pt", device="cpu") as archive:
                    self.assertEqual(archive.metadata()["format"], "direct3d-v3-w8g32")
            with safe_open(Path(config["image_encoder"]) / "model.safetensors",
                           framework="pt", device="cpu") as archive:
                self.assertGreater(len(archive.keys()), 0)
            v, f = upload_coarse(config["coarse_mesh"], torch.device("cpu"))
            mesh = export_mesh(v, f, None)
            np.save(config["raw_output"] + ".v.npy", np.asarray(mesh.vertices, dtype=np.float32))
            np.save(config["raw_output"] + ".f.npy", np.asarray(mesh.faces, dtype=np.int32))
            self.assertFalse(torch.cuda.is_initialized())
            self.assertFalse(any(m.startswith("comfy") for m in sys.modules))

        with patch.object(adapter, "_run_installed", side_effect=cpu_handoff):
            adapter.run(self.job)
        with np.load(self.job["out"], allow_pickle=False) as mesh:
            np.testing.assert_array_equal(mesh["vertices"], self.v)
            np.testing.assert_array_equal(mesh["faces"], self.f)
        self.assertFalse(list(self.work.glob("d3d-*")))

    def test_settings(self):
        job = dict(self.job, resolution=512, gpu_memory="8 GB", steps=4, sharp_edges=True)
        cfg = adapter._prepare(job, self.root, self.work)
        self.assertEqual(cfg["stages"], [512])
        self.assertEqual(cfg["max_tokens"], 150_000)
        self.assertEqual(cfg["surface_extraction"], "dual_contouring")
        self.assertNotIn("STUDIO_VRAM_CAP_GB", os.environ)
        job.update(resolution=1024, gpu_memory="6 GB", max_tokens=40_000)
        cfg = adapter._prepare(job, self.root, self.work)
        self.assertEqual(cfg["stages"], [512, 1024])
        self.assertEqual(cfg["max_tokens"], 40_000)

    def four_views(self):
        paths = []
        for i, name in enumerate(adapter.VIEWS):
            path = self.work / f"{name}.png"
            image = Image.new("RGBA", (24, 32))
            image.paste((40 * (i + 1), 120, 20, 255), (2, 3, 20, 30))
            image.save(path)
            paths.append(str(path))
        return paths

    def test_multiview_profiles_and_order(self):
        from refine_native import _stream_blocks

        views = self.four_views()
        job = dict(self.job, views=views, gpu_memory="8 GB", max_tokens=160000)
        cfg = adapter._prepare(job, self.root, self.work)
        expected = [Path(p).resolve() for p in views]
        self.assertEqual(Path(cfg["image"]), expected[0])
        self.assertEqual([(v["name"], v["azimuth"], Path(v["image"])) for v in cfg["views"]],
                         [("back", 180, expected[2]), ("left", 90, expected[1]), ("right", 270, expected[3])])
        self.assertFalse(cfg["multiview_share_uncond"])
        self.assertEqual(cfg["multiview_mode"], "facing")
        self.assertEqual(cfg["max_tokens"], 160000)
        for mode, tokens in (("12 GB", 200000), ("16 GB", 240000), ("24 GB", 300000)):
            job.update(image=views[0], views=dict(zip(adapter.VIEWS[1:], views[1:])), max_tokens=0,
                       sampler="native", gpu_memory=mode, multiview_speed="fast",
                       stage_steps={"512": 8}, stage_guidance={"1024": 3.0})
            cfg = adapter._prepare(job, self.root, self.work)
            self.assertEqual(cfg["max_tokens"], tokens)
            self.assertEqual([Path(v["image"]) for v in cfg["views"]], expected[1:])
            self.assertTrue(cfg["multiview_share_uncond"])
            self.assertEqual((cfg["guidance_mode"], cfg["accel_mode"]), ("cfg", "lossless"))
            self.assertEqual(cfg["stage_steps"], {"512": 8, "1024": 15, "1536": 15})
            self.assertEqual(cfg["stage_guidance"], {"512": 4, "1024": 3, "1536": 4})
            self.assertEqual(cfg["surface_extraction"], "surface_nets")
        job.update(sampler="worker", steps=20, start_resolution=1024, fit_large_meshes=False,
                   guidance_mode="apg", vram_cap_gb=10.25)
        cfg = adapter._prepare(job, self.root, self.work)
        self.assertEqual(cfg["stages"], [1024, 1536])
        self.assertEqual(cfg["stage_steps"], {"1024": 20, "1536": 20})
        self.assertEqual(cfg["guidance_mode"], "apg")
        self.assertEqual(cfg["token_fit"], "preserve_scale")
        self.assertEqual(os.environ["STUDIO_VRAM_CAP_GB"], "10.25")
        # A new job clears profile overrides, including after an Auto retry.
        cfg = adapter._prepare(dict(self.job, gpu_memory="auto"), self.root, self.work)
        self.assertEqual(cfg["gpu_memory"], "6 GB")
        self.assertEqual(os.environ["STUDIO_VRAM_CAP_GB"], "5.40")
        for capacity, tokens, expected_stream in [(5.4, 5000, True), (8, 70000, False),
                                                   (8, 160000, True), (12, 200000, True),
                                                   (24, 300000, False)]:
            self.assertEqual(_stream_blocks(capacity, tokens), expected_stream)

    def test_invalid_multiview_and_profiles(self):
        views = self.four_views()
        for invalid in [dict(views=views[:3]), dict(views={"left": views[1]}),
                        dict(views=views[:3] + [None]), dict(vram_cap_gb=float("nan")),
                        dict(sampler="native", guidance_mode="fdg"), dict(speed="missing"),
                        dict(stage_steps={"1024": 0}), dict(stage_guidance={"1536": 12}),
                        dict(gpu_memory="7 GB"), dict(start_resolution=1536, resolution=1024)]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                adapter._prepare(dict(self.job, **invalid), self.root, self.work)
        Image.new("RGB", (20, 20)).save(views[-1])
        with self.assertRaisesRegex(ValueError, "right image"):
            adapter._prepare(dict(self.job, views=views), self.root, self.work)

    def test_native_checkpoint_selection(self):
        sys.path[:0] = [str(self.root), str(self.root / "vendor" / "Direct3D-V3")]
        fake = self.work / "assets" / "custom_nodes" / adapter.PACK
        folder = fake.parent.parent / "models" / "diffusion_models"
        folder.mkdir(parents=True)
        for choice in ("auto", "w8g32"):
            self.assertFalse(adapter._originals(fake, [512], "24 GB", "native", choice))
        with self.assertRaisesRegex(ValueError, "native"):
            adapter._originals(fake, [512], "12 GB", "worker", "bf16")
        with self.assertRaisesRegex(ValueError, "weights"):
            adapter._originals(fake, [512], "6 GB", "worker", "other")
        example = folder / "direct3d_v3_1.1_512_bf16.safetensors"
        example.write_bytes(b"broken file")
        for mode in ("6 GB", "8 GB"):
            self.assertFalse(adapter._originals(fake, [512], mode, "native", "auto"))
        with patch.object(adapter, "_check_originals") as validate:
            self.assertFalse(adapter._originals(fake, [512, 1024], "24 GB", "native", "auto"))
            validate.assert_not_called()
            self.assertEqual(adapter._originals(fake, [512], "12 GB", "native", "auto"),
                             {"512": str(example)})
            validate.assert_called_once()
        with self.assertRaisesRegex(FileNotFoundError, "_1024_bf16"):
            adapter._prepare(dict(self.job, weights="bf16", sampler="native"), fake, self.work)
        with self.assertRaisesRegex(ValueError, "Invalid Direct3D"):
            adapter._originals(fake, [512], "12 GB", "native", "bf16")
        self.assertFalse(adapter._originals(fake, [512], "24 GB", "native", "auto"))
        import torch
        self.assertFalse(torch.cuda.is_initialized())

    def test_four_view_latent_rotation_and_guidance(self):
        sys.path[:0] = [str(self.root), str(self.root / "vendor" / "Direct3D-V3")]
        import torch
        import multiview
        import refine_native as native
        from flash_sdpa_compat import install
        install()

        coords = torch.tensor([[0, 8, 8, 15], [0, 15, 8, 8], [0, 8, 8, 0], [0, 0, 8, 8]], dtype=torch.int32)
        frames = [multiview.ViewFrame(coords, 8, 16, a, 0) for a in (0, 90, 180, 270)]
        self.assertEqual([f.coords[i, 3].item() for i,f in enumerate(frames)], [15] * 4)
        values = torch.arange(4 * 512).view(4, 512).float()
        for frame in frames:
            turned = native._turned(values, frame, torch.float32)
            torch.testing.assert_close(turned[:, frame.scatter], values)
        normals = torch.stack([f.direction.float() for f in frames])
        weights = native.view_weights(coords[:, 1:], normals, frames, 16)
        self.assertEqual(weights.argmax(1).tolist(), [0, 1, 2, 3])
        torch.testing.assert_close(weights.sum(1), torch.ones(4))
        weights = multiview.view_weights(coords[:, 1:], frames, 16, mode="facing", normals=normals, feather=1)
        torch.testing.assert_close(weights, torch.eye(4))
        contexts = [torch.tensor([v]) for v in (0.25, 0.50, 0.75, 1.0)]
        calls = []

        class Denoiser:
            patch_size = 8
            out_channels = 1

            def __call__(self, x, coords, layout, t, condition, null_context=False):
                calls.append((float(t), float(condition), null_context))
                return torch.full_like(x, 0.0 if null_context else float(condition))

        model = Denoiser()
        result = multiview.sample_views(model, coords, contexts, frames, weights, torch.Generator().manual_seed(1),
                                        patch_size=8, steps=1, guidance_scale=4, cfg_interval=(.1, .9))
        torch.testing.assert_close(result[:, 0], torch.cat(contexts))
        self.assertEqual(len(calls), 4)
        calls.clear()
        result = native.sample_lcm(model, coords, contexts, frames, weights, seed=2026, steps=2, guidance=4)
        torch.testing.assert_close(result[:, 0], 4 * torch.cat(contexts))
        self.assertEqual(sum(call[2] for call in calls), 4)
        self.assertEqual(len(calls), 12)
        calls.clear()
        shared = native.sample_lcm(model, coords, contexts, frames, weights, seed=2026, steps=2,
                                   guidance=4, share_uncond=True)
        self.assertEqual(sum(call[2] for call in calls), 1)
        torch.testing.assert_close(shared, result)
        calls.clear()
        native.sample_lcm(model, coords, contexts[:1], frames[:1], None, seed=2026, steps=15, guidance=4)
        self.assertEqual(sum(call[2] for call in calls), 12)
        np.testing.assert_allclose(native.simple_sigmas(15)[:4], [1, .934, .867, .800])
        self.assertEqual(native.simple_sigmas(15)[-1], 0.0)
        self.assertFalse(torch.cuda.is_initialized())

    def test_surface_nets_closed_across_sparse_patches(self):
        import torch
        import trimesh
        from refine_surface import surface_nets

        axis = torch.arange(3)
        coords = torch.cartesian_prod(axis, axis, axis).flip(0)
        axis = torch.arange(8)
        xyz = coords[:, None] * 8 + torch.cartesian_prod(axis, axis, axis)
        center, radius = torch.tensor([10.5, 11.5, 12.5]), 6.0
        sdf = (xyz - center).norm(dim=2) - radius
        v, f = surface_nets(sdf + 0.1, coords, 24, threshold=.1, chunk=2)
        mesh = trimesh.Trimesh(vertices=(v.numpy() + .5) * 23, faces=f.numpy(), process=False)
        self.assertTrue(mesh.is_watertight and mesh.is_winding_consistent)
        self.assertGreater(mesh.volume, 0)
        self.assertAlmostEqual(mesh.volume / (4 * np.pi * radius**3 / 3), 1, delta=.06)
        np.testing.assert_allclose(mesh.centroid, center.numpy(), atol=.02)
        # A cell near the far corner of a 1536 grid has a >32-bit signed
        # linear index. It should generate exactly the same mesh translated.
        offset = torch.tensor([180, 182, 185])
        v2, f2 = surface_nets(sdf + .1, coords + offset, 1536, threshold=.1, chunk=7)
        np.testing.assert_allclose(((v2 + .5) * 1535 - offset * 8).numpy(), mesh.vertices, atol=3e-4)
        torch.testing.assert_close(f2, f)
        with self.assertRaisesRegex(ValueError, "No surface"):
            surface_nets(-torch.ones_like(sdf), coords, 24, chunk=1)

    def test_native_cascade_keeps_original_frame(self):
        import torch
        import trimesh
        import refine_native as native
        sys.path[:0] = [str(self.root), str(self.root / "vendor" / "Direct3D-V3")]
        from flash_sdpa_compat import install
        install()
        from direct3d.utils import voxelization

        def synthetic_patches(v, f, size, patch_size, limit, *, on_accepted, **kwargs):
            axis = torch.tensor([size // 16 - 1, size // 16])
            xyz = torch.cartesian_prod(axis, axis, axis)
            on_accepted(8, 8, 0, 1.0)
            return torch.cat([torch.zeros((8, 1)), xyz], 1)

        class Sphere:
            patch_size = 8
            out_channels = 1

            def __call__(self, x, coords, layout, t, condition, null_context=False):
                axis = torch.arange(8)
                local = coords[:, 1:] - coords[:, 1:].amin(0)
                p = local[:, None] * 8 + torch.cartesian_prod(axis, axis, axis)
                return (p - 7.5).norm(dim=2) - 5.0

        log = []
        worker = SimpleNamespace(emit=log.append, _phase_logger=lambda *_: lambda *_: nullcontext(),
                                 _studio_cancelled=lambda: False)
        job = dict(self.job, sampler="native", views=self.four_views(), steps=1)
        config = adapter._prepare(job, self.root, self.work)
        inputs = {s: [torch.ones(1)] * 4 for s in config["stages"]}
        options = (torch.device("cpu"), torch.float32, "off", 5.4)
        with patch.object(native, "_runtime", return_value=options), patch.object(native, "_trim"), \
                patch.object(native, "_encode", return_value=inputs), patch.object(native, "_denoiser", return_value=Sphere()), \
                patch.object(voxelization, "mesh_patches", side_effect=synthetic_patches), \
                patch.object(torch, "autocast", side_effect=lambda *a, **k: nullcontext()):
            native.run_native(worker, config)
        adapter._publish(self.work, Path(job["out"]))
        with np.load(job["out"]) as result:
            v = result["vertices"]
            mesh = trimesh.Trimesh(vertices=v, faces=result["faces"], process=False)
            self.assertTrue(mesh.is_watertight and mesh.is_winding_consistent)
            np.testing.assert_allclose((v.min(0) + v.max(0)) / 2,
                                       (self.v.min(0) + self.v.max(0)) / 2, atol=1e-6)
        self.assertEqual([line for line in log if line.startswith("PROGRESS")],
                         [f"PROGRESS {s} 1 1" for s in (512, 1024, 1536)])
        self.assertFalse(torch.cuda.is_initialized())

    def test_invalid_input_is_not_published(self):
        for invalid in [dict(steps=0), dict(resolution=768), dict(guidance=float("nan")),
                        dict(seed=-1), dict(max_tokens=-1), dict(out=self.job["mesh"])]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                adapter.run(dict(self.job, **invalid))
        np.savez(self.job["mesh"], vertices=self.v, faces=self.f + 1)
        with self.assertRaisesRegex(ValueError, "out-of-range"):
            adapter.run(self.job)
        for alpha in (0, 255):
            Image.new("RGBA", (4, 4), (1, 2, 3, alpha)).save(self.job["image"])
            with self.assertRaisesRegex(ValueError, "RGBA"):
                adapter.run(self.job)
        self.assertFalse(Path(self.job["out"]).exists())

    def test_installed_worker_startup_with_no_gpu(self):
        # Exercise the real runner and its imports up to its hardware check.
        # No model loads or CUDA allocations should occur.
        import torch
        with patch.object(torch.cuda, "is_available", return_value=False):
            for sampler in ("native", "worker"):
                with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                    adapter.run(dict(self.job, sampler=sampler))
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(any(m.startswith("comfy") for m in sys.modules))
        self.assertFalse(Path(self.job["out"]).exists())


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    ASSETS = Path(sys.argv.pop(1)).resolve()
    unittest.main()
