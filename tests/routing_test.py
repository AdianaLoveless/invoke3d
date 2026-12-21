"""Exercise image routing and worker options without loading GPU models."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch
from PIL import Image

pkg = ModuleType("local_studio")
pkg.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules[pkg.__name__] = pkg
from local_studio import pipeline


class ReachedExporter(Exception):
    pass


class RoutingTests(unittest.TestCase):
    def route(self, level, use_clay):
        steps = {}

        def record(runtime, stage, config, *unused):
            steps[stage] = config
            if stage == "mesh":
                raise ReachedExporter
            return 0

        with TemporaryDirectory() as output, patch.object(pipeline, "worker", record):
            with self.assertRaises(ReachedExporter):
                pipeline.run(
                    Image.new("RGB", (96, 96), "blue"),
                    Image.new("RGB", (96, 96), "gray") if use_clay else None,
                    pipeline.Options(resolution=level, save_raw=True, profile="Low VRAM"),
                    output,
                )
            self.assertEqual([f.name for f in Path(output).iterdir()], ["_logs"])
        self.assertEqual(steps["vecshape"]["image"].name, "color.png")
        self.assertTrue(steps["vecshape"]["lean"])
        self.assertEqual(steps["mesh"]["raw_out"].name, "Sculpt-raw.glb")
        return steps

    def test_two_images(self):
        steps = self.route(1536, True)
        self.assertEqual([pair["out"].name for pair in steps["cutout"]["pairs"]], ["color.png", "clay.png"])
        self.assertEqual(steps["refine"]["image"].name, "clay.png")
        self.assertEqual(steps["refine"]["mesh"], steps["vecshape"]["out"])
        self.assertEqual(steps["refine"]["gpu_memory"], "6 GB")
        self.assertEqual(steps["refine"]["resolution"], 1536)
        self.assertEqual(steps["mesh"]["mesh"], steps["refine"]["out"])

    def test_one_image(self):
        steps = self.route(1024, False)
        self.assertEqual(len(steps["cutout"]["pairs"]), 1)
        self.assertEqual(steps["refine"]["image"], steps["vecshape"]["image"])

    def test_shape_alone(self):
        steps = self.route(0, True)
        self.assertEqual(len(steps["cutout"]["pairs"]), 1)
        self.assertNotIn("refine", steps)
        self.assertEqual(steps["mesh"]["mesh"], steps["vecshape"]["out"])


if __name__ == "__main__":
    unittest.main()
