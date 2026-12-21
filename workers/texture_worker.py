"""CPU reference-color texturing for Invoke 3D Studio. Uses only local geometry and a matching cutout."""
from __future__ import annotations

import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy import ndimage as ndi

from texture_preview import Mesh, native, load_glb, write_glb, render_preview
from texture_atlas import Atlas
from texture_camera import read_cutout, register
from texture_material import synthesize


def transfer(v, n, f, rgba, projection):
    lib = native()
    lib.tx_transfer.argtypes = [Mesh] + [ct.c_void_p] * 5
    lib.tx_transfer.restype = ct.c_int
    # Mild shadow compensation for a lit source being reused as a diffuse map.
    table = np.clip(255*(np.arange(256, dtype=np.float32)/255)**.90+.5, 0, 255).astype(np.uint8)
    photo = table[rgba[:, :, :3]]
    xy = projection[:, 1::-1].T
    rgb = np.empty_like(v)
    for i in range(3):
        rgb[:, i] = ndi.map_coordinates(photo[:, :, i], xy, order=1, mode="nearest")
    confidence = projection[:, 2].copy()
    paint, relief = np.empty_like(rgb), np.empty_like(rgb)
    trust = np.empty(len(v), np.float32)
    print("TEXTURE Measuring the shape of the visible and hidden surfaces", flush=True)
    if lib.tx_transfer(Mesh.wrap(v, n, f), rgb.ctypes.data, confidence.ctypes.data,
                       paint.ctypes.data, trust.ctypes.data, relief.ctypes.data):
        raise RuntimeError(lib.tx_error().decode("utf-8", "replace"))
    return photo, paint, trust, relief


def geometry(path):
    """Reconnect the previous atlas's exact seam copies before estimating surface colors."""
    v, n, f, uv, _ = load_glb(path)
    if uv is None:
        return v, n, f
    keys = np.ascontiguousarray(np.column_stack([v, n]), np.float32).view("V24").reshape(-1)
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    if len(first) == len(v):
        return v, n, f
    print(f"TEXTURE Reconnecting {len(v)-len(first):,} previous UV seam vertices", flush=True)
    order = np.argsort(first)
    remap = np.empty(len(order), np.int32)
    remap[order] = np.arange(len(order), dtype=np.int32)
    keep = first[order]
    return v[keep], n[keep], remap[inverse.reshape(-1)][f]


def run(job):
    start = time.monotonic()
    mesh, image, out, preview = (Path(job[name]).resolve() for name in ("mesh", "image", "out", "preview"))
    size = int(job.get("resolution", 2048))
    if size not in (1024, 2048, 4096):
        raise ValueError("Texture resolution must be 1024, 2048 or 4096.")
    if len({mesh, image, out, preview}) != 4 or out.suffix.lower() != ".glb" or preview.suffix.lower() != ".png":
        raise ValueError("Use distinct input files, a .glb model output and a .png preview output.")
    print(f"TEXTURE Registering the reference image for a {size} px CPU bake", flush=True)
    v, n, f = geometry(mesh)
    ref = read_cutout(image)
    projection = register(v, n, f, ref)
    photo, paint, trust, relief = transfer(v, n, f, ref, projection)
    paint = synthesize(v, n, photo, ref[:, :, 3], projection, paint, trust, relief)
    print("TEXTURE Unwrapping the mesh and protecting chart borders", flush=True)
    with Atlas(v, n, f, size) as atlas:
        vertices, normals = v[atlas.indices], n[atlas.indices]
        uv, triangles = atlas.uvs, atlas.faces
        texture = atlas.bake(paint, photo, projection)
    print("TEXTURE Embedding the color map in the GLB", flush=True)
    write_glb(out, vertices, normals, triangles, uv, texture)
    print("TEXTURE Rendering front, side and back", flush=True)
    render_preview(vertices, normals, triangles, uv, texture, preview)
    print(f"RESULT {out} ({len(f):,} triangles, {size} px, {time.monotonic()-start:.1f}s)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    run(json.loads(parser.parse_args().config.read_text(encoding="utf-8-sig")))
