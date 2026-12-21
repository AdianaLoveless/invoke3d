"""WTiVo checks for the embedded Python runtime.

Run without arguments for the fast, offline contract tests. Pass --root PATH
to exercise the installed WTiVo CPU solver and the final mesh worker as well.
The optional test hides all CUDA devices and uses a generated open mesh.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

WORKERS = Path(__file__).resolve().parents[1] / "workers"
sys.path.insert(0, str(WORKERS))
import watertight_worker as worker


def _check_closed(v, f):
    """Every edge must occur in both directions, even after face reduction."""
    keys = []
    for i in range(3):
        a, b = f[:, i].astype(np.uint64), f[:, (i+1) % 3].astype(np.uint64)
        keys.append((np.minimum(a, b) << 32) | (np.maximum(a, b) << 1) | (a < b))
    edges = np.concatenate(keys)
    edges.sort()
    np.testing.assert_array_equal(edges[::2] ^ 1, edges[1::2])
    assert np.all(edges[:-1] != edges[1:])
    a, b, c = v[f].astype(np.float64).transpose(1, 0, 2)
    n = np.cross(b-a, c-a)
    assert np.all(np.linalg.norm(n, axis=1) > 0)
    return float(np.einsum("ij,ij", a, n)/6)


class WatertightTests(unittest.TestCase):
    asset_root = None

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.job = dict(mesh=self.dir/"raw.npz", out=self.dir/"closed.npz", raw_out=self.dir/"raw.glb")
        self.v = np.eye(4, 3, dtype=np.float32)
        self.f = np.asarray([(0, 1, 2), (3, 1, 0), (3, 2, 1), (3, 0, 2)], np.int32)

    def test_workflow_defaults(self):
        self.assertEqual(worker._options(self.job)[3:], ("cuda", "keep_all", 1536, 12_000_000, 32))
        low = dict(self.job, device="cpu", resolution=1024, proxy_points=4_000_000)
        self.assertEqual(worker._options(low)[3:], ("cpu", "keep_all", 1024, 4_000_000, 32))

    def test_reject_invalid_jobs(self):
        for key, value in (("device", "unknown"), ("threads", 0), ("component_mode", "all"),
                           ("resolution", 0), ("proxy_points", -1), ("out", self.job["mesh"]),
                           ("out", "surface.glb"), ("raw_out", self.job["out"])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                worker._options(dict(self.job, **{key: value}))
        with self.assertRaisesRegex(FileNotFoundError, "wtivo.py"):
            worker._backend(self.dir, "cpu")

    def test_reject_bad_surfaces(self):
        worker._validate(self.v, self.f, True, 0)
        with self.assertRaisesRegex(RuntimeError, "edge groups"):
            worker._validate(self.v, self.f, False, 1)
        with self.assertRaisesRegex(RuntimeError, "volume"):
            worker._validate(self.v, self.f[:, ::-1], True, 0)
        with self.assertRaisesRegex(RuntimeError, "collapsed"):
            worker._validate(self.v, np.vstack([self.f, [0, 0, 1]]), True, 0)

    def test_coincident_clamped_anchors(self):
        v = np.concatenate((np.eye(3), -np.eye(3))).astype(np.float32)
        f = np.array([[0, 1, 2], [1, 3, 2], [3, 4, 2], [4, 0, 2],
                      [1, 0, 5], [3, 1, 5], [4, 3, 5], [0, 4, 5]], np.int32)
        v[0] = v[1] = [.5, .5, 0.]
        original, topology = v.copy(), f.copy()
        worker._validate(v, f, True, 0)
        self.assertGreater(_check_closed(v, f), 0)
        np.testing.assert_array_equal(f, topology)
        np.testing.assert_array_equal(v[2:], original[2:])
        self.assertLess(np.linalg.norm(v[:2]-original[:2], axis=1).max(), .001)

    def test_graph_devices_and_file_handoff(self):
        # Inspect the GPU call contract without acquiring a GPU. Real native
        # CPU integration below also covers the optional raw mesh export.
        for device in ("cpu", "cuda"):
            np.savez(self.job["mesh"], vertices=self.v, faces=self.f[:-1])
            wt = Mock()
            field = Mock()
            wt.LABEL_THRESHOLD, wt.LABEL_QUERY_PADDING = .003, 0
            field.sample_tet_labels.return_value = (np.array([1], np.uint8), 0.)
            wt.direct_thick_points.return_value = (self.v, np.zeros(3), np.ones(3), field)
            wt.core.tetrahedralize_neighbors.return_value = (self.v, np.array([[0, 1, 2, 3]]),
                                                              np.full((1, 4), -1))
            wt._legacy_cpp.graph_cut_cbk_neighbors_v42.return_value = (np.array([1], np.uint8),)
            wt._legacy_cpp.surface_extraction_neighbors_v3.return_value = (self.v, self.f)
            wt.gpupr.surface_extraction_topology_cuda.return_value = (self.v, self.f)
            wt.direct_thin_mesh_owned.return_value = (self.v, self.f, True, 0)
            with patch.object(worker, "_backend", return_value=wt):
                worker.run(dict(self.job, comfy_root=self.dir, device=device))
            wt.configure_resolutions.assert_called_once_with(1536, 1536, 12_000_000, 1.0)
            self.assertEqual(wt.direct_thin_mesh_owned.call_args.args[1:],
                             (32, 0., 3., "auto", True, 1., .1, "keep_all"))
            if device == "cpu":
                wt.topology_to_cuda_chunked.assert_not_called()
                wt.gpupr_graph_cut_fast_v630.assert_not_called()
                self.assertEqual(wt._legacy_cpp.graph_cut_cbk_neighbors_v42.call_args.args[-2:], (20., 32))
            else:
                self.assertEqual([c.args[-1] for c in wt.topology_to_cuda_chunked.call_args_list],
                                 ["neighbors", "tets"])
                self.assertEqual(wt.gpupr_graph_cut_fast_v630.call_args.args[-5:],
                                 (20., 32, 1024, 2_000_000, 8))
            v, f = worker._load_mesh(self.job["out"])
            np.testing.assert_array_equal(v, self.v)
            np.testing.assert_array_equal(f, self.f)
            self.assertEqual(v.dtype, np.float32)
            self.assertEqual(f.dtype, np.int32)

    def test_real_cpu_closure_and_reduction(self):
        if self.asset_root is None:
            self.skipTest("Pass --root PATH to run the installed WTiVo CPU test.")
        from texture_preview import load_glb
        import trimesh
        shape = trimesh.creation.icosphere(subdivisions=2, radius=.5)
        v = np.asarray(shape.vertices, np.float32).copy()
        v[:, 0] *= .68 + .17*v[:, 1]
        v[:, 2] *= 1.2 + .12*v[:, 0]
        v += np.array([.11, -.07, .03], np.float32)
        f = np.asarray(shape.faces, np.int32)
        expected = _check_closed(v, f)
        np.savez(self.job["mesh"], vertices=v, faces=f[3:])

        def launch(stage, options):
            path = self.dir / f"{stage}.json"
            path.write_text(json.dumps(options, default=str), encoding="utf-8-sig")
            command = [sys.executable, "-s", "-B", "-u", "-X", "utf8",
                       str(WORKERS/f"{stage}_worker.py"), "--config", str(path)]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1")
            proc = subprocess.run(command, env=env, cwd=self.dir, capture_output=True, timeout=300,
                                  encoding="utf-8", errors="replace")
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            return proc.stdout

        log = launch("watertight", dict(self.job, comfy_root=self.asset_root, device="cpu",
                                          resolution=256, proxy_points=125_000, threads=4))
        self.assertIn("WATERTIGHT 100", log)
        self.assertIn("CPU graph cut", log)
        rv, _, rf, _, _ = load_glb(self.job["raw_out"])
        np.testing.assert_array_equal(rv, v)
        np.testing.assert_array_equal(rf, f[3:])
        sv, sf = worker._load_mesh(self.job["out"])
        self.assertAlmostEqual(_check_closed(sv, sf)/expected, 1, delta=.1)
        output = self.dir / "output.glb"
        preview = self.dir / "preview.png"
        audit = self.dir / "surface.json"
        launch("mesh", dict(mesh=self.job["out"], cleanup=False, target_faces=60_000,
                            out=output, preview=preview, resolution=512, comfy_root=self.asset_root, audit=audit))
        reduced, _, triangles, _, _ = load_glb(output)
        report = json.loads(audit.read_text(encoding="utf-8"))
        self.assertTrue(report["watertight"])
        self.assertEqual(report["faces"], len(triangles))
        self.assertLessEqual(len(triangles), 60_000)
        self.assertAlmostEqual(_check_closed(reduced, triangles)/expected, 1, delta=.1)
        np.testing.assert_allclose(reduced.min(axis=0), v.min(axis=0), atol=.03)
        np.testing.assert_allclose(reduced.max(axis=0), v.max(axis=0), atol=.03)
        self.assertTrue(preview.is_file())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--root", type=Path)
    args, rest = parser.parse_known_args()
    WatertightTests.asset_root = args.root.resolve() if args.root else None
    unittest.main(argv=[sys.argv[0], *rest], verbosity=2)
