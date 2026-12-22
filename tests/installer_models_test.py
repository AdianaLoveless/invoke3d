"""Exercise the standalone model plan without loading weights or using the network."""
from pathlib import Path, PurePosixPath
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assets import bf16_files, component_files
from installer.models import entries
from studio_paths import REFINER
from workers.ultra_neural import check_weights


class ModelPlanTests(unittest.TestCase):
    def test_pins_and_access(self):
        features = {"direct", "vecshape", "ultratex", "cutout", "wtivo", "trellis2", "pixal3d", "bf16"}
        rows = list(entries(features))
        self.assertEqual(len(rows), len({row["path"].casefold() for row in rows}))
        for row in rows:
            with self.subTest(file=row["path"]):
                path = PurePosixPath(row["path"])
                self.assertIn(path.parts[0], ("models", "custom_nodes"))
                self.assertNotIn("..", path.parts)
                self.assertNotIn("\\", row["path"])
                self.assertGreater(row["size"], 0)
                self.assertRegex(row["sha256"], r"^[a-f0-9]{64}$")
                if row["url"]:
                    self.assertRegex(row["url"], r"^https://(huggingface\.co|www\.modelscope\.ai)/.+/resolve/[a-f0-9]{40}/")
                else:
                    self.assertRegex(row["source"], r"^https://huggingface\.co/facebook/dinov3-.+/tree/[a-f0-9]{40}$")
        manual = {row["path"] for row in rows if row["url"] is None}
        direct = f"custom_nodes/{REFINER}/models/Direct3D-V3-1.1"
        self.assertEqual(manual, {f"{direct}/image_encoder/{name}" for name in
                                  ("model.safetensors", "config.json", "preprocessor_config.json")})
        self.assertEqual({row["path"] for row in entries({"direct"}) if row["url"]}, {
            f"{direct}/shape_transformers_{resolution}/{name}"
            for resolution in (512, 1024, 1536) for name in ("model.safetensors", "config.json")
        })
        self.assertEqual(list(entries({"wtivo"})), [])

    def test_model_selection_matches_workers(self):
        for feature in ("trellis2", "pixal3d", "bf16"):
            expected = bf16_files(".") if feature == "bf16" else component_files(".", feature)
            self.assertEqual({Path(item["path"]) for item in entries({feature})}, set(expected))
        self.assertEqual(len(list(entries({"trellis2", "pixal3d"}))), 4)
        with tempfile.TemporaryDirectory() as tmp:
            paths = {Path(tmp) / item["path"] for item in entries({"ultratex"})}
            for file in paths:
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(b"test")
            self.assertEqual(set(check_weights(tmp).values()), paths)

    def test_base_is_public_and_independent(self):
        rows = list(entries({"vecshape", "cutout"}))
        self.assertTrue(all(row["url"] for row in rows))
        paths = {row["path"] for row in rows}
        for component in ("VecShape_int8/dit", "VecShape_int8/vea", "facebook/dinov2-large"):
            self.assertIn(f"models/{component}/model.safetensors", paths)
            self.assertIn(f"models/{component}/config.json", paths)
        self.assertIn("models/VecShape_int8/model_index.json", paths)
        self.assertIn("models/background_removal/birefnet.safetensors", paths)


if __name__ == "__main__":
    unittest.main()
