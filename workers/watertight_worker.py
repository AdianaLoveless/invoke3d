"""Isolated WTiVo reconstruction for 3D Studio, from one raw NPZ to one closed NPZ.

Load the installed WTiVo 1.1 standalone API by path. No graph engine, node
registration, network, model downloads or changes to the WTiVo tree are needed.
Only this short-lived process owns the native libraries, CUDA context and grids.
The downstream mesh worker handles the face target with solid cleanup disabled.
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mesh_worker import _glb, _load_mesh


PACK = "WTiVo-WatertightVoxel-ComfyuiNode"
# WTiVo's prebuilt Python 3.12 runner imports all three extensions, including
# the GPU module when the actual cut runs entirely on the CPU.
FILES = ("wtivo.py", "build/cppmodules.cp312-win_amd64.pyd",
         "build/cellocut_gpupr_fast.pyd", "build/cellocut_vdb_watertight.pyd",
         "build/libgmp-10.dll", "build/tbb12.dll", "build/tbbmalloc.dll")


def _progress(percent, message):
    print(f"WATERTIGHT {percent} {message}", flush=True)


def _options(job):
    source, out = (Path(job[key]).resolve() for key in ("mesh", "out"))
    raw = Path(job["raw_out"]).resolve() if job.get("raw_out") else None
    if source.suffix.lower() != ".npz" or out.suffix.lower() != ".npz" or source == out:
        raise ValueError("WTiVo requires distinct .npz input and output files.")
    if raw and raw.suffix.lower() != ".glb":
        raise ValueError("The optional raw mesh output must be a .glb file.")
    device = str(job.get("device", "cuda")).lower()
    mode = str(job.get("component_mode", "keep_all"))
    resolution = int(job.get("resolution", 1536))
    points = int(job.get("proxy_points", 12_000_000))
    threads = int(job.get("threads", 32))
    if device not in ("cpu", "cuda"):
        raise ValueError("Choose cpu or cuda for the WTiVo graph cut.")
    if mode not in ("auto", "keep_all", "largest"):
        raise ValueError("Choose auto, keep_all or largest for the WTiVo component mode.")
    if not 256 <= resolution <= 8192 or not 4 <= points <= 100_000_000 or threads < 1:
        raise ValueError("Invalid WTiVo resolution, proxy point budget or thread count.")
    return source, out, raw, device, mode, resolution, points, threads


def _backend(root, device):
    root = Path(root).resolve()
    pack = root / "custom_nodes" / PACK
    missing = [name for name in FILES if not (pack / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing WTiVo files in {pack}: {', '.join(missing)}")
    sys.path[:] = [s for s in sys.path if Path(s).resolve() != root]
    if device == "cpu":
        # The standalone library's memory reporters also query Torch. Keep the
        # video card hidden even while those reporters run in the CPU process.
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    spec = importlib.util.spec_from_file_location("_studio_wtivo", pack / "wtivo.py")
    wt = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(wt)
    except (ImportError, OSError) as exc:
        raise RuntimeError("WTiVo native libraries failed to load. Check its Windows x64 Python 3.12 "
                           "build, Torch/CUDA runtime and TBB/GMP DLLs.") from exc
    if device == "cpu":
        api = getattr(wt, "_legacy_cpp", None)
        if not all(hasattr(api, name) for name in ("graph_cut_cbk_neighbors_v42", "surface_extraction_neighbors_v3")):
            raise RuntimeError("This WTiVo build lacks the CPU cBK solver. Use the CUDA profile or solid cleanup.")
    elif not wt.torch.cuda.is_available():
        raise RuntimeError("WTiVo CUDA needs a visible NVIDIA device. Select CPU WTiVo or solid cleanup.")
    return wt


def _graph(wt, source, raw, device, threads):
    vertices, faces = _load_mesh(source)
    if not np.all(np.ptp(vertices, axis=0) > 1e-20):
        raise ValueError("WTiVo needs a nonzero mesh extent on each axis.")
    if raw:
        _glb(raw, vertices, faces)
    _progress(8, "Sampling the source surface with OpenVDB")
    # PixelArtistry 01–04 use feature weight 1.5, a three-voxel narrow band,
    # clamped QEF anchors and the original WTiVo normal/distance weights.
    points, lo, hi, field = wt.direct_thick_points(
        None, 1.5, threads, 3.0, True, 1.0, 0.1,
        input_vertices_array=vertices, input_faces_array=faces)
    del vertices, faces
    _progress(25, f"Tetrahedralizing {len(points):,} proxy points")
    v, cells, neighbors = wt.core.tetrahedralize_neighbors(np.ascontiguousarray(points, np.float64), threads)
    del points
    if not len(cells):
        raise RuntimeError("WTiVo could not build a volume from this mesh.")
    if device == "cuda":
        # Upload one table and release its host storage before sampling the other.
        neighbors = wt.topology_to_cuda_chunked(neighbors, "neighbors")
    _progress(48, f"Classifying {len(cells):,} tetrahedra")
    labels, _ = field.sample_tet_labels(
        np.ascontiguousarray(v, np.float64), np.ascontiguousarray(cells, np.int32),
        np.ascontiguousarray(lo, np.float64), np.ascontiguousarray(hi, np.float64),
        float(wt.LABEL_QUERY_PADDING), float(wt.LABEL_THRESHOLD), threads)
    del field
    labels = np.ascontiguousarray(labels, np.uint8).reshape(-1)
    if len(labels) != len(cells):
        raise RuntimeError("WTiVo returned incomplete cell labels.")
    # Both solvers use the pack's exact reduced graph with lambda_fill 20.
    if device == "cpu":
        _progress(60, "Closing gaps with the CPU graph cut")
        api = wt._legacy_cpp
        cut = api.graph_cut_cbk_neighbors_v42(v, cells, neighbors, labels, 20.0, threads)[0]
        _progress(74, "Extracting the closed surface")
        return list(api.surface_extraction_neighbors_v3(cut, v, cells, neighbors, threads))
    _progress(60, "Closing gaps with the CUDA graph cut")
    cells = wt.topology_to_cuda_chunked(cells, "tets")
    cut = wt.gpupr_graph_cut_fast_v630(v, cells, neighbors, labels, 20.0, threads, 1024, 2_000_000, 8)
    _progress(74, "Extracting the closed surface")
    return list(wt.gpupr.surface_extraction_topology_cuda(cut, v, cells, neighbors, threads))


def _normals(vertices, faces):
    a, b, c = vertices[faces].transpose(1, 0, 2)
    return np.cross(b-a, c-a)


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _separate_anchors(vertices, faces, collapsed):
    """Separate coincident QEF anchors while retaining every triangle and vertex ID."""
    if np.any(np.diff(np.sort(collapsed, axis=1), axis=1) == 0):
        raise RuntimeError("WTiVo returned collapsed triangle indices. Try solid cleanup.")
    p = vertices[collapsed]
    same = np.all(p == np.roll(p, 1, axis=1), axis=2)
    adjust = same | np.roll(same, -1, axis=1)
    adjust[~adjust.any(axis=1)] = True  # Collinear anchors with distinct coordinates.
    ids = np.unique(collapsed[adjust])
    marked = np.zeros(len(vertices), bool)
    marked[ids] = True
    # Find the one-ring of each affected anchor. Even with a large source
    # mesh, very few vertices need attention after conversion to float32.
    star = []
    for start in range(0, len(faces), 100_000):
        tris = faces[start:start+100_000]
        star.append(tris[marked[tris].any(axis=1)])
    star = np.concatenate(star)
    row, column = np.nonzero(marked[star])
    indices = np.searchsorted(ids, star[row, column])
    total = np.zeros((len(ids), 3), np.float64)
    for offset in (1, 2):
        np.add.at(total, indices, vertices[star[row, (column+offset) % 3]])
    old = vertices[ids]
    delta = total / (2*np.bincount(indices)[:, None]) - old
    normals = _normals(vertices, star)
    sound = _dot(normals, normals) >= 1e-31
    # Move only toward adjacent anchors. Never reverse a neighboring face or
    # open a hole by throwing away a topologically necessary sliver.
    for step in (.00025, .001, .004, .01):
        vertices[ids] = old + step*delta
        changed = _normals(vertices, star)
        if np.all(_dot(changed, changed) >= 1e-31) and np.all(_dot(normals, changed)[sound] > 0):
            distance = np.linalg.norm(vertices[ids]-old, axis=1).max()
            print(f"WTiVo separated {len(ids):,} coincident anchors. Maximum move {distance:.3g}.", flush=True)
            return
    vertices[ids] = old
    raise RuntimeError("WTiVo could not separate collapsed triangles safely. Try another resolution or solid cleanup.")


def _validate(vertices, faces, closed, bad):
    if not closed or bad:
        raise RuntimeError(f"WTiVo found {bad:,} invalid edge groups. Try a higher resolution or solid cleanup.")
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4
            or faces.ndim != 2 or faces.shape[1] != 3 or len(faces) < 4
            or not np.isfinite(vertices).all() or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("WTiVo returned invalid geometry.")
    # mesh_worker removes collapsed triangles. FaithC sometimes clamps two
    # anchors to the same grid edge, even with a valid edge-degree audit.
    volume = 0.
    collapsed = []
    for start in range(0, len(faces), 100_000):
        tris = faces[start:start+100_000]
        normal = _normals(vertices, tris)
        invalid = _dot(normal, normal) < 1e-31
        if np.any(invalid):
            collapsed.append(tris[invalid])
        volume += np.sum(_dot(vertices[tris[:, 0]], normal), dtype=np.float64)/6.
    if collapsed:
        _separate_anchors(vertices, faces, np.concatenate(collapsed))
    if not np.isfinite(volume) or volume <= 0:
        raise RuntimeError("WTiVo produced no positive solid volume.")
    print(f"WTiVo audit: {len(faces):,} triangles, zero bad edge groups, volume {volume:.8g}", flush=True)


def run(job):
    started = time.monotonic()
    source, out, raw, device, mode, resolution, points, threads = _options(job)
    _progress(1, f"Loading WTiVo {device.upper()} at {resolution} with {points:,} proxy points")
    wt = _backend(job["comfy_root"], device)
    wt.configure_resolutions(resolution, resolution, points, 1.0)
    payload = _graph(wt, source, raw, device, threads)
    # No graph data should be resident when the final signed field is allocated.
    gc.collect()
    if device == "cuda":
        wt.torch.cuda.empty_cache()
    wt.compact_host_heap()
    _progress(80, "Reconstructing the signed surface with FaithC")
    vertices, faces, closed, bad = wt.direct_thin_mesh_owned(
        payload, threads, 0.0, 3.0, "auto", True, 1.0, 0.1, mode)
    vertices = np.ascontiguousarray(vertices, np.float32)
    faces = np.ascontiguousarray(faces, np.int32)
    _progress(96, "Checking the watertight surface")
    _validate(vertices, faces, closed, bad)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".wtivo-", dir=out.parent) as tmp:
        artifact = Path(tmp) / "sealed.npz"
        np.savez(artifact, vertices=vertices, faces=faces)
        artifact.replace(out)
    _progress(100, "Watertight surface ready for face reduction")
    print(f"RESULT {out} ({len(faces):,} triangles, {time.monotonic()-started:.1f}s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    run(json.loads(parser.parse_args().config.read_text(encoding="utf-8-sig")))
