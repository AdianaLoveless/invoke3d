"""Finish a local Y-up triangle mesh and render three CPU views. No graphics device or server required."""
from __future__ import annotations

import argparse
import ctypes as ct
import json
import math
import os
from pathlib import Path
import struct
import sys
from typing import Any


def _load_native():
    path = Path(__file__).with_name("mesh_native.dll")
    try:
        dll = ct.CDLL(str(path.resolve()))
    except OSError as exc:
        raise RuntimeError(f"Could not load {path.name}. Rebuild with mesh_build.cmd for Windows x64.") from exc
    if dll.mesh_abi() != 1:
        raise RuntimeError("mesh_native.dll and mesh_worker.py are different versions.")
    dll.mesh_error.restype = ct.c_char_p
    dll.mesh_free.argtypes = [ct.c_void_p]
    dll.mesh_free.restype = None
    dll.mesh_prepare.argtypes = [F32_PTR, I32, I32_PTR, I32, I32, I32, ct.POINTER(MeshView)]
    dll.mesh_prepare.restype = ct.c_void_p
    dll.mesh_render.argtypes = [ct.c_void_p, ct.c_float, ct.c_float, I32, I32, ct.c_void_p]
    dll.mesh_render.restype = ct.c_int
    return dll


I32 = ct.c_int32
F32_PTR = ct.POINTER(ct.c_float)
I32_PTR = ct.POINTER(I32)


class MeshView(ct.Structure):
    _fields_ = [
        ("vertices", F32_PTR), ("faces", I32_PTR), ("normals", F32_PTR),
        ("vertex_count", I32), ("face_count", I32),
    ]


def _load_mesh(path):
    import numpy as np

    with np.load(path, allow_pickle=False) as src:
        v, f = src["vertices"], src["faces"]
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or v.dtype.kind != "f":
        raise ValueError("Expected vertices as an N x 3 floating-point array.")
    if f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu":
        raise ValueError("Expected triangles as an M x 3 integer array.")
    if max(len(v), len(f)) > 100_000_000:
        raise ValueError("The surface exceeds this worker's 100 million element limit.")
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError("Invalid triangle vertex index.")
    if not np.isfinite(v).all():
        raise ValueError("The mesh contains non-finite coordinates.")
    return np.ascontiguousarray(v, np.float32), np.ascontiguousarray(f, np.int32)


def _glb(path, vertices, faces, normals=None):
    """Stream aligned glTF 2.0 buffers directly from NumPy or the native mesh."""
    arrays = [vertices, faces]
    attrs = {"POSITION": 0}
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": len(vertices), "type": "VEC3",
         "min": vertices.min(axis=0).tolist(), "max": vertices.max(axis=0).tolist()},
        {"bufferView": 1, "componentType": 5125, "count": faces.size, "type": "SCALAR"},
    ]
    if normals is not None:
        attrs["NORMAL"] = 2
        arrays.append(normals)
        accessors.append({"bufferView": 2, "componentType": 5126, "count": len(vertices), "type": "VEC3"})
    views = []
    size = 0
    for i, arr in enumerate(arrays):
        views.append({"buffer": 0, "byteOffset": size, "byteLength": arr.nbytes, "target": 34963 if i == 1 else 34962})
        size += arr.nbytes
    doc = {
        "asset": {"version": "2.0", "generator": "3D Studio for Invoke 1.2.0 by @AdianaLoveless"},
        "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"name": path.stem, "mesh": 0}],
        "meshes": [{"name": path.stem, "primitives": [{"attributes": attrs, "indices": 1, "material": 0}]}],
        "materials": [{"name": "Clay", "pbrMetallicRoughness": {
            "baseColorFactor": [0.74, 0.74, 0.74, 1], "metallicFactor": 0, "roughnessFactor": 0.76}}],
        "buffers": [{"byteLength": size}], "bufferViews": views, "accessors": accessors,
    }
    blob = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
    blob += b" " * (-len(blob) % 4)
    total = 28 + len(blob) + size
    if total >= 2**32:
        raise ValueError("The mesh exceeds the 4 GiB GLB container limit. Use a smaller target.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.write(struct.pack("<4sIII4s", b"glTF", 2, total, len(blob), b"JSON"))
        file.write(blob)
        file.write(struct.pack("<I4s", size, b"BIN\0"))
        for arr in arrays:
            file.write(memoryview(arr).cast("B"))
    print(f"MESH Saved {path.name} ({len(vertices):,} vertices, {len(faces):,} triangles)", flush=True)


def _preview(path, dll, handle):
    import numpy as np
    from PIL import Image

    result = Image.new("RGB", (1792, 1024), (8, 13, 19))
    # Hero, profile, and reverse views all come from the actual exported surface.
    for name, x, y, w, h, yaw, pitch in [
        ("front", 0, 0, 1088, 1024, -13, 6),
        ("side", 1090, 0, 702, 511, 84, 5),
        ("back", 1090, 513, 702, 511, 169, 6),
    ]:
        print(f"MESH Rendering {name}", flush=True)
        pixels = np.empty((2*h, 2*w, 3), np.uint8)
        if dll.mesh_render(handle, math.radians(yaw), math.radians(pitch), 2*w, 2*h, pixels.ctypes.data):
            raise RuntimeError(dll.mesh_error().decode("utf-8", "replace"))
        view = Image.fromarray(pixels).resize((w, h), Image.Resampling.LANCZOS)
        result.paste(view, (x, y))
    path.parent.mkdir(parents=True, exist_ok=True)
    result.save(path, format="PNG", compress_level=4)


def run(config: dict[str, Any]):
    if config.get("comfy_root"):
        root = Path(config["comfy_root"]).resolve()
        sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != root]
    import numpy as np

    path, out, preview = (Path(config[k]).resolve() for k in ("mesh", "out", "preview"))
    raw = Path(config["raw_out"]).resolve() if config.get("raw_out") else None
    audit = config.get("audit")
    audit = Path(audit).resolve() if isinstance(audit, (str, os.PathLike)) and audit else None
    if audit is not None and audit in (path, out, preview, raw):
        raise ValueError("Use a distinct file for the mesh audit report.")
    if out.suffix.lower() != ".glb" or preview.suffix.lower() != ".png" or (
        raw and (raw == out or raw.suffix.lower() != ".glb")
    ) or path.suffix.lower() != ".npz":
        raise ValueError("Expected a .npz input, distinct .glb outputs and a .png preview.")
    limit = int(config.get("target_faces", 2_000_000))
    resolution = int(config.get("resolution", 512))
    if not 0 <= limit <= 100_000_000 or resolution not in (512, 1024, 1536):
        raise ValueError("Choose a non-negative triangle target and a resolution of 512, 1024 or 1536.")
    dll = _load_native()
    vertices, faces = _load_mesh(path)
    if raw:
        _glb(raw, vertices, faces)
    view = MeshView()
    handle = dll.mesh_prepare(vertices.ctypes.data_as(F32_PTR), len(vertices),
                              faces.ctypes.data_as(I32_PTR), len(faces),
                              resolution if config.get("cleanup", True) else 0, limit, ct.byref(view))
    del vertices, faces
    if not handle:
        raise RuntimeError(dll.mesh_error().decode("utf-8", "replace"))
    try:
        _glb(out, np.ctypeslib.as_array(view.vertices, (view.vertex_count, 3)),
             np.ctypeslib.as_array(view.faces, (view.face_count, 3)),
             np.ctypeslib.as_array(view.normals, (view.vertex_count, 3)))
        _preview(preview, dll, handle)
    finally:
        dll.mesh_free(handle)
    if audit is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from watertight_audit import audit_glb

        print("MESH Checking the saved surface", flush=True)
        report = audit_glb(out, audit)
        print(f"MESH Audit {json.dumps(report)}", flush=True)
    print(f"RESULT {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    run(json.loads(parser.parse_args().config.read_text(encoding="utf-8-sig")))
