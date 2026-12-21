"""Fast offline unit checks, without loading Invoke or any CUDA models."""
import io
import os
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
pkg = ModuleType("local")
pkg.__path__ = [str(ROOT)]
sys.modules["local"] = pkg
from local import pipeline as p


class PipelineTests(unittest.TestCase):
    def test_safe_directories(self):
        self.assertEqual(p.safe_name(r"..\..\Car? *"), "Car")
        self.assertEqual(p.safe_name("   "), "Sculpt")
        self.assertEqual(p.safe_name("CON"), "Mesh-CON")
        self.assertEqual(p.safe_name("模型"), "模型")
        self.assertEqual(len(p.safe_name("x"*500)), 48)

    def test_mask_modes(self):
        with TemporaryDirectory() as root:
            path = Path(root)
            pairs = []
            image = Image.new("RGB", (64, 100), "red")
            p.prepare_image(image, path, "color", "Auto", pairs)
            self.assertEqual(len(pairs), 1)
            with self.assertRaises(ValueError):
                p.prepare_image(image, path, "color", "Use alpha", pairs)
            image = image.convert("RGBA")
            image.putalpha(0)
            with self.assertRaises(ValueError):
                p.prepare_image(image, path, "clay", "Auto", pairs)
            image.paste((20,40,50,255),(10,10,40,90))
            target = p.prepare_image(image, path, "clay", "Auto", pairs)
            self.assertEqual(len(pairs), 1)
            with Image.open(target) as out:
                self.assertEqual(image.tobytes(), out.tobytes())

    def test_progress(self):
        steps = [p.progress_line("refine",f"PROGRESS {res} {i} 8",1536)[1]
                 for res in p.STAGES for i in range(1,9)]
        self.assertEqual(steps,sorted(steps))
        self.assertGreater(steps[0], .23)
        self.assertLess(steps[-1], .84)
        for res in p.STAGES:
            embedded = "Diffusion sampling:  12%|██ | 1/8 [00:04<00:28, 4.05s/it]PROGRESS 512 2 8"
            self.assertEqual(p.progress_line("refine",embedded,res),p.progress_line("refine","PROGRESS 512 2 8",res))
            self.assertGreater(p.progress_line("refine",embedded,res)[1], p.SHAPE_END[res])
            self.assertLess(p.progress_line("vecshape","[VecShape] Extracting surface",res)[1],p.SHAPE_END[res])
            self.assertAlmostEqual(p.progress_line("refine",f"PROGRESS {res} 8 8",res)[1],.82)
        self.assertIsNone(p.progress_line("refine", "INFO loading", 512))
        self.assertIn("VecShape",p.progress_line("vecshape","[VecShape] Sampling 3/49",0)[0])

    def test_cancellation(self):
        with TemporaryDirectory() as root:
            temp = Path(root)
            (temp / "fake_worker.py").write_text("import time\nprint('hello',flush=True)\ntime.sleep(90)")
            log = io.StringIO()
            timer = time.monotonic()
            with patch.object(p,"WORKERS",temp):
                with self.assertRaises(InterruptedError):
                    p.worker(p.Runtime.local(), "fake", {}, temp, log,
                             lambda: "hello" in log.getvalue() or time.monotonic()-timer>8, print, 0)
            self.assertIn("hello", log.getvalue())
            self.assertLess(time.monotonic()-timer, 12)
            print(log.getvalue())
            self.assertNotIn("unavailable", log.getvalue())

    def test_atomic_failure(self):
        with TemporaryDirectory() as root:
            with patch.object(p,"worker", side_effect=RuntimeError("deliberate failure")):
                with self.assertRaisesRegex(RuntimeError,"deliberate failure"):
                    p.run(Image.new("RGB",(64,64)),None,p.Options(),root)
            self.assertEqual([x.name for x in Path(root).iterdir()], ["_logs"])
            self.assertFalse(p.GPU_LOCK.locked())

    def test_bad_mesh(self):
        with TemporaryDirectory() as root:
            path=Path(root)/"file.glb"
            path.write_bytes(b"x"*80)
            with self.assertRaises(ValueError):
                p.glb_counts(path)


if __name__ == "__main__":
    unittest.main()
