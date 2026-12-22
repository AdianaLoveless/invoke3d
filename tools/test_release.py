"""Offline release packaging checks. Run with python -B tools/test_release.py."""
import io
import json
import unittest
from zipfile import ZipFile
from build_release import reviewed, encode, digest


class ReleaseTests(unittest.TestCase):
    def test_exclude_private_and_binary_data(self):
        for path, content in [
            ("studio.json", b"{}"), ("workers/other.dll", b"MZ"),
            ("workers/mesh_native.dll", b"unexpected rebuild"), ("docs/backup.pt", b"model"),
            ("installer/pack.json", b"{}"), ("docs/config.md", b"hf_" + b"a"*32),
            ("../README.md", b""), ("docs/guide.md", b"C:" + b"/Users/name/file"),
        ]:
            with self.subTest(path=path), self.assertRaises(ValueError):
                reviewed(path, content)

    def test_determinism_and_manifest(self):
        files = {"Install.cmd": reviewed("Install.cmd", b"one\ntwo\r\n"), "LICENSE": b"test"}
        data = encode(files)
        self.assertEqual(data, encode(dict(reversed(list(files.items())))))
        with ZipFile(io.BytesIO(data)) as z:
            self.assertEqual(z.read("invoke3d/Install.cmd"), b"one\r\ntwo\r\n")
            self.assertEqual(json.loads(z.read("invoke3d/installer/pack.json")),
                             {k: digest(v) for k, v in files.items()})


if __name__ == "__main__":
    unittest.main()
