"""Offline checks for selecting and extracting the standalone Direct3D worker."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from installer import io_support, refiner
from studio_paths import REFINER


class RefinerInstallerTests(unittest.TestCase):
    def test_feature_selection(self):
        self.assertEqual(refiner.PACK, REFINER)
        self.assertEqual(refiner.requirements({"vecshape", "cutout"}), [])
        pins = set(refiner.requirements({"direct"}))
        self.assertEqual(pins, set(refiner.requirements({"bf16"})))
        self.assertIn("transformers==4.57.6", pins)
        self.assertFalse(any(req.startswith(("torch==", "torchvision==", "gguf==")) for req in pins))
        extras = set(refiner.requirements({"direct", "ultratex"})) - pins
        self.assertTrue(any(req.startswith("gguf==") for req in extras))
        for features in ({"direct"}, {"bf16"}, {"direct", "ultratex"}, {"ultratex"}, set()):
            compile(refiner.smoke(features), "<refiner smoke>", "exec")

    def test_no_download_when_disabled(self):
        for features, dry_run in (({"vecshape"}, False), ({"ultratex"}, False), ({"direct"}, True)):
            ctx = Mock(features=features, dry_run=dry_run)
            refiner.install(ctx)
            ctx.fetch.assert_not_called()

    def test_standalone_files_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = io_support.Context(tmp, {"direct"}, log=lambda _: None)
            archive = ctx.home / "upstream.zip"
            expected = refiner._FILES | {
                "accel/__init__.py", "vendor/Direct3D-V3/direct3d/pipeline.py",
                "vendor/Direct3D-V3/direct3d/models/sparse_dit.py",
            }
            unwanted = {"models.json", "__init__.py", "nodes.py", "setup.cmd", "setup_windows.py",
                        "models/weights.safetensors", "accel/extra.dll", ".runtime/Scripts/python.exe"}
            with zipfile.ZipFile(archive, "w") as source:
                for name in expected | unwanted:
                    source.writestr(f"{refiner.PACK}-{refiner.REVISION}/{name}", b"fixture")
            ctx.fetch = Mock(return_value=archive)
            refiner.install(ctx)
            ctx.fetch.assert_called_once_with(
                refiner.URL, refiner.SHA256, f"direct3d-{refiner.REVISION}.zip"
            )
            target = ctx.root / "custom_nodes" / REFINER
            self.assertEqual(expected, {
                p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file()
            })


if __name__ == "__main__":
    unittest.main()
