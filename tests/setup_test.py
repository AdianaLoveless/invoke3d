"""Local settings and public metadata. No dependency downloads or server."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import studio_paths as studio
from configure import problems, write_config


class SetupTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name).resolve()
        self.asset=self.path/"Portable 3D/ComfyUI"
        (self.asset/"custom_nodes").mkdir(parents=True)
        self.target=self.path/"profile/3D Studio/paths.json"
        override=patch.dict(os.environ, {"INVOKE3D_CONFIG":str(self.target)})
        override.start()
        self.addCleanup(override.stop)

    def test_paths_and_save(self):
        paths=studio.settings(dict(asset_root=str(self.asset.parent),cache=str(self.path/"cache")))
        self.assertEqual(paths["root"],self.asset)
        self.assertEqual(paths["dino"],self.asset/"models/facebook/dinov2-large")
        write_config(paths,self.target)
        self.assertEqual(paths,studio.read_settings())

    def test_bad_config(self):
        with self.assertRaises(FileNotFoundError):
            studio.read_settings()
        self.target.parent.mkdir(parents=True)
        for bad in ("", "[]", "{}", '{"asset_root":"relative"}'):
            self.target.write_text(bad)
            with self.assertRaises(ValueError):
                studio.read_settings()

    def test_separate_qwen_folder(self):
        folder=self.path/"Separate models"
        paths=studio.settings(dict(asset_root=str(self.asset),qwen=str(folder),cache=str(self.path/"cache")))
        write_config(paths,self.target)
        self.assertEqual(studio.read_settings()["qwen"], folder)
        failures=list(problems(paths, "qwen"))
        self.assertTrue(any(str(folder/"diffusion_models") in message for message in failures))
        self.assertFalse(any("VecShape" in message or "ultratex" in message for message in failures))

    def test_no_private_settings_in_repo(self):
        paths=studio.settings(dict(asset_root=str(self.asset)))
        with self.assertRaises(ValueError):
            write_config(paths,ROOT/"test.invalid.json")

    def test_optional_files(self):
        paths=studio.settings(dict(asset_root=str(self.asset)))
        full=list(problems(paths,"full"))
        self.assertTrue(any("birefnet" in msg for msg in full))
        self.assertTrue(any("Qwen" in msg for msg in full))
        self.assertTrue(any("Direct3D" in msg for msg in full))
        minimal=list(problems(paths,"reference",alpha=True))
        self.assertFalse(any("birefnet" in msg or "Qwen" in msg or "Direct3D" in msg for msg in minimal))

    def test_byline(self):
        templates=list((ROOT/"workflows").glob("*.json"))
        self.assertEqual(len(templates),10)
        for path in templates:
            doc=json.loads(path.read_text("utf-8"))
            self.assertEqual(doc["version"],studio.VERSION)
            self.assertEqual(doc["author"],studio.AUTHOR)
            self.assertEqual(doc["contact"],"https://github.com/"+studio.AUTHOR)
            data=doc["nodes"][0]["data"]
            self.assertEqual(data["version"],studio.VERSION)
            self.assertEqual(data["nodePack"],"invoke3d")
        self.assertIn("@"+studio.AUTHOR,(ROOT/"viewer/index.html").read_text("utf-8"))
        for filename in ("mesh_worker.py", "texture_preview.py"):
            self.assertIn("3D Studio for Invoke "+studio.VERSION+" by @"+studio.AUTHOR,
                          (ROOT/"workers"/filename).read_text("utf-8"))


if __name__=="__main__":
    unittest.main()
