"""Standalone CPU texture tests. Run with the same Python used by texture_worker.py."""
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
WORKERS = Path(__file__).resolve().parent
sys.path.insert(0, str(WORKERS))

import numpy as np
from PIL import Image

from mesh_worker import _glb
from texture_atlas import Atlas
from texture_camera import read_cutout
from texture_preview import load_glb, render_glb, write_glb
from texture_worker import geometry, run


def sphere(steps=4):
    """Subdivide an octahedron to get closed geometry without downloading any assets."""
    points = list(np.concatenate((np.eye(3), -np.eye(3))))
    faces = []
    for a, b, c in product(range(2), repeat=3):
        t = (3*a, 3*b+1, 3*c+2)
        faces.append(t[::-1] if (a+b+c) % 2 else t)
    for _ in range(steps):
        split, edges = [], {}

        def midpoint(a, b):
            key = (min(a, b), max(a, b))
            if key not in edges:
                p = points[a]+points[b]
                edges[key] = len(points)
                points.append(p/np.linalg.norm(p))
            return edges[key]

        for a, b, c in faces:
            x, y, z = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            split.extend(((a, x, z), (b, y, x), (c, z, y), (x, y, z)))
        faces = split
    normals = np.asarray(points, np.float32)
    return normals*.5, normals, np.asarray(faces, np.int32)


class TextureTest(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def test_glb_uv_convention(self):
        v, n, f = sphere(0)
        uv = v[:, :2] + .5
        image = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        path = self.root / "round trip.glb"
        write_glb(path, v, n, f, uv, image, flip_v=True)
        q, r, t, texcoords, tex = load_glb(path)
        for original, restored in [(v, q), (n, r), (f, t), (image, np.asarray(tex)),
                                   (uv[:, 0], texcoords[:, 0]), (1-uv[:, 1], texcoords[:, 1])]:
            np.testing.assert_array_equal(original, restored)

    def test_atlas_winding_borders_and_lifetime(self):
        v, n, f = sphere()
        with Atlas(v, n, f, 1024) as atlas:
            self.assertGreater(atlas.chart_count, 1)
            self.assertLess(atlas.chart_count, 100)
            np.testing.assert_array_equal(atlas.indices[atlas.faces], f)
            uv = atlas.uvs
            self.assertTrue(np.all((uv > 0) & (uv < 1)))
            a, b, c = uv[atlas.faces].transpose(1, 0, 2)
            # In top-origin GLB coordinates, each outward triangle winds clockwise.
            area = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (c[:, 0]-a[:, 0])*(b[:, 1]-a[:, 1])
            self.assertTrue(np.all(area < 0))
            paint = np.full(v.shape, (39, 137, 227), np.float32)
            image = np.asarray(atlas.bake(paint))
            x, y = (uv*1024).astype(int).T
            # Even border vertices should sample valid colors from padded charts.
            np.testing.assert_allclose(image[y, x], paint[atlas.indices], atol=1)
        with self.assertRaisesRegex(RuntimeError, "released"):
            atlas.bake(paint)

    def test_subpixel_uv_winding(self):
        # Valid source triangles can become thinner than one packed float step.
        # Reconstruct both a narrow sliver and a subpixel speck at another scale.
        v = np.array([[0, 0, 0], [1e-10, 0, 0], [0, 1, 0],
                      [1, 0, 0], [2, 0, 0], [1, 1, 0],
                      [0, 0, 0], [1e-9, 0, 0], [0, 1e-9, 0],
                      [0, 0, 0], [2e-6, 0, 0], [0, 1e-8, 0]], np.float32)
        n = np.full(v.shape, (0, 0, 1), np.float32)
        f = np.arange(len(v), dtype=np.int32).reshape(-1, 3)
        with Atlas(v, n, f, 1024) as atlas:
            np.testing.assert_array_equal(atlas.indices[atlas.faces], f)
            a, b, c = atlas.uvs[atlas.faces].transpose(1, 0, 2)
            area = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (c[:, 0]-a[:, 0])*(b[:, 1]-a[:, 1])
            self.assertTrue(np.all(area < 0))
            # Blender converts V back to bottom-origin coordinates on import.
            va, vb, vc = 1-a[:, 1], 1-b[:, 1], 1-c[:, 1]
            area = (b[:, 0]-a[:, 0])*(vc-va) - (c[:, 0]-a[:, 0])*(vb-va)
            self.assertTrue(np.all(area > 0))

    def test_cpu_transfer_and_rewrap(self):
        v, n, f = sphere()
        path = self.root / "base.glb"
        _glb(path, v, f, n)
        source, model, preview = (self.root / p for p in ("source.png", "colored.glb", "preview.png"))
        y, x = np.mgrid[-128:128, -128:128]
        photo = np.empty((256, 256, 4), np.uint8)
        photo[x < 0] = (230, 96, 34, 255)
        photo[x >= 0] = (35, 129, 221, 255)
        photo[x*x+y*y > 110**2, 3] = 0
        Image.fromarray(photo).save(source)
        spec = self.root / "job.json"
        spec.write_text(json.dumps(dict(mesh=path, image=source, out=model, preview=preview,
                                        resolution=1024), default=str), encoding="utf-8-sig")
        result = subprocess.run([sys.executable, "-s", "-B", str(WORKERS / "texture_worker.py"),
                                 "--config", str(spec)], capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for mark in ("TEXTURE Initial charts", "TEXTURE Atlas", "TEXTURE Rendering", "RESULT "):
            self.assertIn(mark, result.stdout)
        q, _, t, uv, image = load_glb(model)
        self.assertEqual(image.size, (1024, 1024))
        self.assertGreater(len(q), len(v))
        u, w = (uv[t].mean(axis=1)*1024).astype(int).T
        colors = np.asarray(image)[w, u].astype(float)
        x, y, z = q[t].mean(axis=1).T
        for index, mask in [(0, (x < -.14) & (z > .30)), (2, (x > .14) & (z > .30))]:
            mean = colors[mask].mean(axis=0)
            self.assertGreater(mean[index]-mean[2-index], 100)
        self.assertGreater(np.min(colors[z < -.30].mean(axis=1)), 10)
        restored, normals, triangles = geometry(model)
        self.assertEqual(len(restored), len(v))
        np.testing.assert_array_equal(restored[triangles], v[f])
        np.testing.assert_array_equal(normals[triangles], n[f])
        with Image.open(preview) as check:
            self.assertEqual(check.size, (1792, 1024))
        reload = self.root / "rerender.png"
        render_glb(model, reload)
        self.assertEqual(preview.read_bytes(), reload.read_bytes())

    def test_reject_invalid_data(self):
        source = self.root / "bad.png"
        for alpha in (0, 255):
            Image.new("RGBA", (64, 64), (225, 210, 90, alpha)).save(source)
            with self.assertRaises(ValueError):
                read_cutout(source)
        v, n, f = sphere(0)
        f[0, 0] = len(v)
        with self.assertRaises(ValueError):
            Atlas(v, n, f)
        with self.assertRaises(ValueError):
            run(dict(mesh="input.glb", image=source, out="input.glb", preview="out.png", resolution=1024))


if __name__ == "__main__":
    unittest.main(verbosity=2)
