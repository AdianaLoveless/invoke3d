"""Offline checks of the on-disk mesh audit, using only NumPy and the standard library."""
from collections import defaultdict
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

WORKERS = Path(__file__).resolve().parents[1] / "workers"
sys.path.insert(0, str(WORKERS))
import mesh_worker as mesh
import watertight_audit as audit


class AuditTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.glb = Path(tmp.name) / "mesh.glb"
        self.report = Path(tmp.name) / "report.json"
        self.v = np.eye(4, 3, dtype=np.float32)
        self.f = np.array([[0, 1, 2], [3, 1, 0], [3, 2, 1], [3, 0, 2]], np.int32)

    def write_and_audit(self, faces):
        mesh._glb(self.glb, self.v, faces)
        stats = audit.audit_glb(self.glb, self.report)
        self.assertEqual(stats, json.loads(self.report.read_text(encoding="utf-8")))
        return stats

    def test_closed_mesh_and_version(self):
        stats = self.write_and_audit(self.f)
        self.assertEqual(stats, dict(vertices=4, faces=4, edges=6, open_edges=0, nonmanifold_edges=0,
                                    orientation_errors=0, bad_edges=0, degenerate_faces=0, closed=True,
                                    winding_consistent=True, watertight=True))
        self.assertIn(b"3D Studio for Invoke 1.2.0", self.glb.read_bytes())

    def test_distinct_failure_categories(self):
        stats = self.write_and_audit(self.f[:-1])
        self.assertEqual(stats["open_edges"], 3)
        self.assertFalse(stats["closed"])
        self.assertFalse(stats["watertight"])
        stats = self.write_and_audit(np.vstack([self.f, self.f[0]]))
        self.assertEqual(stats["nonmanifold_edges"], 3)
        self.assertEqual(stats["bad_edges"], 3)
        self.assertFalse(stats["closed"])
        self.assertFalse(stats["watertight"])
        faces = self.f.copy()
        faces[0] = faces[0, ::-1]
        stats = self.write_and_audit(faces)
        self.assertEqual(stats["orientation_errors"], 3)
        self.assertTrue(stats["closed"])
        self.assertFalse(stats["winding_consistent"])
        self.assertFalse(stats["watertight"])
        self.v[0] = self.v[1]
        stats = self.write_and_audit(self.f)
        self.assertEqual(stats["bad_edges"], 0)
        self.assertEqual(stats["degenerate_faces"], 2)
        self.assertFalse(stats["watertight"])

    def test_bounded_partitions_and_chunks(self):
        # Compare against a separate edge multimap, including a group larger
        # than an entire bucket and multiple identical triangles.
        rng = np.random.default_rng(8)
        self.v = rng.normal(size=(53, 3)).astype(np.float32)
        faces = np.vstack([rng.integers(len(self.v), size=(4317, 3), dtype=np.int32),
                           np.tile(self.f[0], (182, 1))])
        directions = defaultdict(list)
        for a, b, c in faces:
            for x, y in ((a, b), (b, c), (c, a)):
                directions[min(x, y), max(x, y)].append(x > y)
        singles = sum(len(d) == 1 for d in directions.values())
        overused = sum(len(d) > 2 for d in directions.values())
        same = sum(len(d) == 2 and d[0] == d[1] for d in directions.values())
        expected = self.write_and_audit(faces)
        self.assertEqual(expected["edges"], len(directions))
        self.assertEqual(expected["open_edges"], singles)
        self.assertEqual(expected["nonmanifold_edges"], overused)
        self.assertEqual(expected["orientation_errors"], same)
        self.assertEqual(expected["bad_edges"], singles+overused+same)
        with patch.multiple(audit, _KEY_LIMIT=96, _CHUNK=17, _VERTEX_LIMIT=0):
            self.assertEqual(audit.audit_glb(self.glb), expected)

    def test_bad_file_does_not_replace_report(self):
        self.write_and_audit(self.f)
        original = self.report.read_bytes()
        with self.assertRaises(ValueError):
            audit.audit_glb(self.glb, self.glb)
        self.glb.write_bytes(self.glb.read_bytes()[:-4])
        with self.assertRaises(ValueError):
            audit.audit_glb(self.glb, self.report)
        self.assertEqual(self.report.read_bytes(), original)
        self.f[0, 0] = len(self.v)
        with self.assertRaises(ValueError):
            self.write_and_audit(self.f)

    def test_mesh_worker_audits_only_for_report_paths(self):
        job = dict(mesh=self.glb.with_suffix(".npz"), out=self.glb, preview=self.glb.with_suffix(".png"),
                   resolution=512, target_faces=0, cleanup=False)
        np.savez(job["mesh"], vertices=self.v, faces=self.f)
        with patch.object(mesh, "_preview"), patch.object(audit, "audit_glb", wraps=audit.audit_glb) as call:
            mesh.run(dict(job, audit=True))
            call.assert_not_called()
            mesh.run(dict(job, audit=str(self.report)))
            call.assert_called_once_with(self.glb.resolve(), self.report.resolve())
        with self.assertRaises(ValueError):
            mesh.run(dict(job, audit=self.glb))


if __name__ == "__main__":
    unittest.main(verbosity=2)
