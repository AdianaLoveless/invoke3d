"""CPU-only smoke tests. Run with the same Python used for mesh_worker.py."""
from pathlib import Path
import json
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image


WORKER = Path(__file__).resolve().with_name("mesh_worker.py")


def read_glb(path):
    """Check the GLB structure independently of the writer, including buffer offsets."""
    with Path(path).open("rb") as f:
        magic, version, total, count, typ = struct.unpack("<4sIII4s", f.read(20))
        assert (magic, version, total, typ) == (b"glTF", 2, Path(path).stat().st_size, b"JSON")
        doc = json.loads(f.read(count))
        size, typ = struct.unpack("<I4s", f.read(8))
        assert (size, typ) == (doc["buffers"][0]["byteLength"], b"BIN\0")
        blob = f.read(size)
        assert len(blob) == size and not f.read(1)

    def read(index):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        dtype = {5125: np.uint32, 5126: np.float32}[acc["componentType"]]
        width = {"VEC3": 3, "SCALAR": 1}[acc["type"]]
        assert view["byteLength"] == 4 * width * acc["count"]
        return np.frombuffer(blob, dtype, width * acc["count"], view["byteOffset"]).reshape(-1, 3)

    primitive = doc["meshes"][0]["primitives"][0]
    attrs = primitive["attributes"]
    v = read(attrs["POSITION"])
    f = read(primitive["indices"])
    assert np.isfinite(v).all() and f.max() < len(v)
    if "NORMAL" in attrs:
        n = read(attrs["NORMAL"])
        assert v.shape == n.shape and np.allclose(np.linalg.norm(n, axis=1), 1.0, atol=1e-5)
    return v, f


def assert_closed(v, f):
    pairs = np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])).astype(np.uint64)
    a, b = pairs[:, 0], pairs[:, 1]
    keys = (np.minimum(a, b) << np.uint64(32)) + 2 * np.maximum(a, b) + (a < b)
    keys.sort()
    assert len(np.unique(keys)) == len(keys)
    assert np.all((keys[::2] ^ keys[1::2]) == 1), "Edges should be paired with opposite winding."
    # Positive signed volume confirms exterior orientation.
    xyz = v[f].astype(np.float64)
    assert np.einsum("ij,ij->", xyz[:, 0], np.cross(xyz[:, 1], xyz[:, 2])) > 0


class TestCPUWorker(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.v = np.array([[.28, 0, 0], [-.28, 0, 0], [0, .15, 0], [0, -.11, 0],
                           [0, 0, .22], [0, 0, -.12]], np.float32)
        self.f = np.array([[0, 2, 4], [4, 2, 1], [1, 2, 5], [5, 2, 0],
                           [4, 3, 0], [1, 3, 4], [5, 3, 1], [0, 3, 5]], np.int32)
        self.options = dict(mesh=str(self.root / "source.npz"), out=str(self.root / "out.glb"),
                            preview=str(self.root / "Preview.png"), resolution=512, target_faces=10000)

    def invoke(self, **kwargs):
        np.savez(self.options["mesh"], vertices=self.v, faces=self.f)
        config = self.root / "input.json"
        config.write_text(json.dumps({**self.options, **kwargs}), encoding="utf-8")
        return subprocess.run([sys.executable, "-s", "-B", str(WORKER), "--config", str(config)],
                              capture_output=True, text=True, timeout=120)

    def test_raw_and_reduced(self):
        raw = self.root / "raw.glb"
        p = self.invoke(raw_out=str(raw), cleanup=True)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        v, f = read_glb(raw)
        np.testing.assert_array_equal(v, self.v)
        np.testing.assert_array_equal(f, self.f)
        v, f = read_glb(self.options["out"])
        self.assertEqual(len(f), self.options["target_faces"])
        assert_closed(v, f)
        with Image.open(self.options["preview"]) as im:
            self.assertEqual(im.size, (1792, 1024))
            luminance = np.asarray(im.convert("L"))
            for view in (luminance[:, :1088], luminance[:511, 1090:], luminance[513:, 1090:]):
                self.assertGreater(np.count_nonzero(view > 100), .025 * view.size)

    def test_clean_disabled(self):
        p = self.invoke(cleanup=False, target_faces=0)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        v, f = read_glb(self.options["out"])
        np.testing.assert_array_equal(v, self.v)
        np.testing.assert_array_equal(f, self.f)

    def test_high_resolution_near_corner(self):
        # A sample just inside the narrow-band cutoff with two centroids
        # straddling z=1154. Previously those rounded to one float position,
        # two faces vanished during compaction, and four edges were open.
        s = 14.0 - 0.93990 / np.sqrt(2.0)
        self.v = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0],
                           [s, s, 1150], [s-4, s, 1150], [s, s-4, 1150]], np.float32) / np.float32(1535)
        self.f = np.array([[0, 1, 2], [3, 4, 5]], np.int32)
        p = self.invoke(resolution=1536, cleanup=True, target_faces=0)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        v, f = read_glb(self.options["out"])
        self.assertEqual((len(v), len(f)), (138, 268))
        self.assertEqual(len(np.unique(v, axis=0)), len(v))
        assert_closed(v, f)

    def test_invalid_indices_and_empty_mesh(self):
        self.f[0, 1] = len(self.v)
        p = self.invoke()
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("Invalid triangle", p.stderr)
        self.f[:] = 0
        p = self.invoke()
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("nondegenerate", p.stderr)
        self.assertFalse(Path(self.options["out"]).exists())

    def test_leak_detection_distinguishes_small_and_wide_openings(self):
        # The same box with a square opening on its +Z face. A seven-voxel
        # hole used to create an unwanted second skin on the entire inside.
        # The deliberately open, 60-voxel version must stay hollow.
        for width in (7, 60):
            with self.subTest(width=width):
                gap = width / (2 * 511)
                v = []
                for x, y, z in ((.072, .255, -.084), (.072, .255, .084), (gap, gap, .084)):
                    v.extend([[-x, -y, z], [x, -y, z], [x, y, z], [-x, y, z]])
                f = [[0, 2, 1], [0, 3, 2]]
                for ring in (0, 4):
                    for k in range(4):
                        a, b = ring + k, ring + (k + 1) % 4
                        f.extend([[a, b, b + 4], [a, b + 4, a + 4]])
                self.v = np.array(v, np.float32)
                self.f = np.array(f, np.int32)
                p = self.invoke(resolution=512, cleanup=True, target_faces=25000)
                self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
                v, f = read_glb(self.options["out"])
                assert_closed(v, f)
                a, b, c = v[f].astype(np.float64).transpose(1, 0, 2)
                volume = np.einsum("ij,ij->", a, np.cross(b, c)) / 6
                fill = volume / np.ptp(v, axis=0).prod()
                if width == 7:
                    self.assertGreater(fill, .97)
                else:
                    self.assertLess(fill, .12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
