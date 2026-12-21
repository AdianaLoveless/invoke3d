"""Offline CPU integration test. Run with .runtime/Scripts/python.exe -I -B refine_test.py COMFY_ROOT."""

import os
from pathlib import Path
import sys
import tempfile
import unittest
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
                self.assertEqual(f"shape_transformers_{pipe._read_config(path + '/config.json')['resolution']}", key)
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
            with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                adapter.run(self.job)
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(any(m.startswith("comfy") for m in sys.modules))
        self.assertFalse(Path(self.job["out"]).exists())


if __name__ == "__main__":
    ASSETS = Path(sys.argv.pop(1)).resolve()
    unittest.main()
