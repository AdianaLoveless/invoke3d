"""Offline CPU tests for the Invoke 3D preview worker.

Run with the same interpreter as proxy_worker.py, e.g. python -s -B proxy_test.py.
"""
import hashlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "workers"))
import proxy_worker as proxy
import texture_preview as preview


def fixture(path):
    # Duplicate the cylindrical seam vertices exactly and give each side its own UV.
    u, v = np.meshgrid(np.linspace(0, 1, 129), np.linspace(0, 1, 65))
    angle = u * (2 * np.pi)
    angle[:, -1] = 0
    n = np.dstack((np.cos(angle), np.zeros_like(u), np.sin(angle))).reshape(-1, 3)
    pos = n.copy()
    pos[:, 1] = 2*v.ravel() - 1
    uv = np.dstack((u, v)).reshape(-1, 2)
    ring = u.shape[1]
    p = np.arange(u.size).reshape(u.shape)[:-1,:-1].ravel()
    faces = np.vstack([np.column_stack((p, p+ring, p+1)), np.column_stack((p+1, p+ring, p+ring+1))])
    texture = Image.new("RGB", (2048, 1024), "#f78d49")
    texture.paste("#3486c9", (1024, 0, 2048, 1024))
    preview.write_glb(path, pos, n, faces, uv, texture)
    # Add an independent normalized RGB vertex color with interleaved byte padding.
    raw = path.read_bytes()
    length = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20+length])
    blob = raw[28+length:]
    rgba = np.column_stack((uv, np.ones(len(uv)), np.zeros(len(uv))))
    colors = np.round(rgba * 255).astype(np.uint8).tobytes()
    doc["bufferViews"].append(dict(buffer=0, byteOffset=len(blob), byteLength=len(colors), byteStride=4, target=34962))
    accessors = doc["accessors"]
    doc["meshes"][0]["primitives"][0]["attributes"]["COLOR_0"] = len(accessors)
    accessors.append(dict(bufferView=len(doc["bufferViews"])-1, count=len(uv), componentType=5121,
                          type="VEC3", normalized=True))
    doc["materials"][0]["doubleSided"] = True
    blob += colors
    doc["buffers"][0]["byteLength"] = len(blob)
    payload = json.dumps(doc).encode()
    payload += b" " * (-len(payload) % 4)
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(payload) + len(blob), len(payload), b"JSON")
                     + payload + struct.pack("<I4s", len(blob), b"BIN\0") + blob)


class TestProxy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.source, self.out = Path(tmp.name) / "texture.glb", Path(tmp.name) / "proxy.glb"
        fixture(self.source)
        self.config = dict(mesh=self.source, out=self.out, target_faces=1600, resolution=512)

    def test_seams_colors_normals_and_texture(self):
        before = hashlib.sha256(self.source.read_bytes()).hexdigest()
        n, f = proxy.run(self.config)
        self.assertEqual(hashlib.sha256(self.source.read_bytes()).hexdigest(), before)
        self.assertTrue(1500 <= f <= 1650)
        doc, original, _, _ = proxy._read(self.source)
        result, fields, idx, images = proxy._read(self.out)
        for key in ("materials", "samplers", "textures"):
            self.assertEqual(result[key], doc[key])
        self.assertEqual(fields.keys(), original.keys())
        self.assertEqual(len(fields["POSITION"]), n)
        with Image.open(io.BytesIO(images[0])) as im:
            self.assertEqual(im.size, (512, 256))
            self.assertEqual(im.getpixel((16, 128)), (247, 141, 73))
            self.assertEqual(im.getpixel((480, 128)), (52, 134, 201))
        uv = fields["TEXCOORD_0"]
        keys = (uv[:, 0]*128 + uv[:, 1]*64*129).astype(int)
        for name, values in fields.items():
            np.testing.assert_array_equal(values, original[name][keys])
        self.assertTrue(np.any(uv[:, 0] == 0) and np.any(uv[:, 0] == 1))
        self.assertLess(np.ptp(uv[idx, 0].reshape(-1, 3), axis=1).max(), 0.2)
        self.assertEqual(fields["COLOR_0"].strides[0], 4)
        self.assertTrue(result["accessors"][-1]["normalized"])
        # Independent Studio reader must load the result without any conversion.
        _, _, faces, texcoords, texture = preview.load_glb(self.out)
        self.assertEqual(len(faces), f)
        self.assertEqual(texture.size, (512, 256))
        np.testing.assert_array_equal(texcoords, uv)

    def test_below_cap_is_lossless(self):
        proxy.run(self.config | {"target_faces": 200000, "resolution": 2048})
        _, fields, idx, images = proxy._read(self.out)
        _, original, src, textures = proxy._read(self.source)
        np.testing.assert_array_equal(idx, src)
        self.assertEqual(images, textures)
        for name, values in fields.items():
            np.testing.assert_array_equal(values, original[name])

    def test_remove_only_opposing_coincident_pairs(self):
        faces = np.array([[4, 2, 3], [1, 2, 3], [1, 5, 2], [3, 2, 4], [2, 3, 1]], dtype=np.uint32)
        clean = proxy._remove_folds(faces.ravel())
        np.testing.assert_array_equal(clean.reshape(-1, 3), faces[[1, 2, 4]])

    def test_failures_preserve_files(self):
        before = self.source.read_bytes()
        self.out.write_bytes(b"old")
        for invalid in (dict(out=self.source), dict(target_faces=0), dict(resolution=-1)):
            with self.assertRaises(ValueError):
                proxy.run(self.config | invalid)
        self.assertEqual(self.source.read_bytes(), before)
        self.source.write_bytes(before[:-4])
        with self.assertRaises(ValueError):
            proxy.run(self.config)
        self.assertEqual(self.out.read_bytes(), b"old")


if __name__ == "__main__":
    unittest.main()
