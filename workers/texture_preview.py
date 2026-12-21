"""CPU preview and glTF helpers for a single untransformed Y-up mesh with one base color texture.

All calls use top-origin normalized UVs like glTF. Set flip_v=True only when supplying
bottom-origin coordinates. load_glb() returns positions, normals, faces, UVs and a PIL RGB image.
"""
from __future__ import annotations
import argparse
import ctypes as ct
import io
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image


class Mesh(ct.Structure):
    _fields_ = [("vertices", ct.c_void_p), ("normals", ct.c_void_p), ("faces", ct.c_void_p),
                ("nv", ct.c_int32), ("nf", ct.c_int32)]

    @classmethod
    def wrap(cls, v, n, f):
        # The caller retains these validated contiguous arrays for the native call.
        return cls(v.ctypes.data, n.ctypes.data, f.ctypes.data, len(v), len(f))


def native():
    try:
        lib = ct.CDLL(str(Path(__file__).resolve().with_name("texture_native.dll")))
    except OSError as error:
        raise RuntimeError("The CPU texture DLL is missing or incompatible. Run texture_build.cmd on Windows x64.") from error
    if lib.tx_version() != 1:
        raise RuntimeError("Rebuild texture_native.dll to match the texture worker.")
    lib.tx_error.restype = ct.c_char_p
    lib.tx_render.argtypes = [Mesh, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int, ct.c_float, ct.c_float,
                              ct.c_void_p, ct.c_int, ct.c_int]
    lib.tx_render.restype = ct.c_int
    lib.tx_raster.argtypes = [Mesh, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_int]
    lib.tx_raster.restype = ct.c_int
    return lib


def _rgb(texture):
    if isinstance(texture, Image.Image):
        return texture.convert("RGB") if texture.mode != "RGB" else texture
    a = np.asarray(texture)
    if a.ndim != 3 or a.shape[2] not in (3, 4) or a.dtype != np.uint8:
        raise ValueError("Texture must be a PIL image or H x W x 3/4 uint8 array.")
    return Image.fromarray(np.ascontiguousarray(a[:, :, :3]))


def _arrays(vertices, normals, faces, uvs, flip_v=False):
    v = np.ascontiguousarray(vertices, np.float32)
    f = np.asarray(faces)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) < 3 or not np.isfinite(v).all():
        raise ValueError("Expected finite N x 3 mesh positions.")
    if f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in "iu" or f.min() < 0 or f.max() >= len(v):
        raise ValueError("Expected in-range integer M x 3 triangles.")
    f = np.ascontiguousarray(f, np.int32)
    if normals is None:
        n = np.zeros_like(v)
        for start in range(0, len(f), 100000):
            t = f[start:start + 100000]
            a, b, c = v[t].transpose(1, 0, 2)
            cross = np.cross(b-a, c-a)
            for j in range(3):
                np.add.at(n, t[:, j], cross)
        length = np.linalg.norm(n, axis=1, keepdims=True)
        n /= np.maximum(length, 1e-20)
        n[length[:, 0] < 1e-20] = (0, 1, 0)
    else:
        n = np.ascontiguousarray(normals, np.float32)
        if n.shape != v.shape or not np.isfinite(n).all():
            raise ValueError("Expected one finite normal per vertex.")
    if uvs is None:
        return v, n, f, None
    uv = np.ascontiguousarray(uvs, np.float32)
    if uv.shape != (len(v), 2) or not np.isfinite(uv).all():
        raise ValueError("Expected one finite UV pair per vertex.")
    if flip_v:
        uv = uv.copy()
        uv[:, 1] = 1.0 - uv[:, 1]
    return v, n, f, uv


def load_glb(path):
    """Read a single embedded, untransformed glTF 2.0 triangle mesh. No external resources are followed."""
    path = Path(path)
    with path.open("rb") as file:
        magic, version, total, size, kind = struct.unpack("<4sIII4s", file.read(20))
        if (magic, version, total, kind) != (b"glTF", 2, path.stat().st_size, b"JSON") or size > 8_000_000:
            raise ValueError("Expected a valid binary glTF 2.0 model.")
        doc = json.loads(file.read(size))
        length, kind = struct.unpack("<I4s", file.read(8))
        if kind != b"BIN\0" or length + size + 28 != total:
            raise ValueError("Missing or truncated GLB binary chunk.")
        binary = file.tell()
        if len(doc["meshes"]) != 1 or len(doc["meshes"][0]["primitives"]) != 1:
            raise ValueError("Expected one mesh with one primitive.")
        prim = doc["meshes"][0]["primitives"][0]
        if prim.get("mode", 4) != 4:
            raise ValueError("Only indexed triangle meshes are supported.")

        def view(index):
            b = doc["bufferViews"][index]
            start, count = b.get("byteOffset", 0), b["byteLength"]
            if b.get("buffer", 0) or min(start, count) < 0 or start + count > length:
                raise ValueError("Invalid GLB buffer view.")
            file.seek(binary + start)
            return b

        def get(idx, width):
            a = doc["accessors"][idx]
            b = view(a["bufferView"])
            dt = np.dtype({5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]])
            if a["type"] != {1: "SCALAR", 2: "VEC2", 3: "VEC3"}[width] or "sparse" in a:
                raise ValueError("Unsupported GLB attribute layout.")
            n, offset = a["count"], a.get("byteOffset", 0)
            step = b.get("byteStride", width * dt.itemsize)
            if min(n, offset) < 0 or step < width*dt.itemsize or offset + (n-1)*step + width*dt.itemsize > b["byteLength"]:
                raise ValueError("Invalid GLB attribute bounds.")
            if step == width*dt.itemsize:
                file.seek(offset, 1)
                result = np.fromfile(file, dt, count=n*width).reshape(n, width)
            else:
                result = np.ndarray((n, width), dt, file.read(b["byteLength"]), offset, (step, dt.itemsize)).copy()
            if a.get("normalized", False) and dt.kind == "u":
                result = result.astype(np.float32) / np.iinfo(dt).max
            return result

        attrs = prim["attributes"]
        v = get(attrs["POSITION"], 3)
        n = get(attrs["NORMAL"], 3) if "NORMAL" in attrs else None
        f = get(prim["indices"], 1).reshape(-1, 3)
        uv = get(attrs["TEXCOORD_0"], 2) if "TEXCOORD_0" in attrs else None
        texture = None
        if "material" in prim:
            pbr = doc["materials"][prim["material"]].get("pbrMetallicRoughness", {})
            if "baseColorTexture" in pbr:
                src = doc["textures"][pbr["baseColorTexture"]["index"]]["source"]
                image = doc["images"][src]
                if "bufferView" not in image:
                    raise ValueError("Expected an embedded base color image.")
                b = view(image["bufferView"])
                with Image.open(io.BytesIO(file.read(b["byteLength"]))) as im:
                    texture = im.convert("RGB")
    return (*_arrays(v, n, f, uv), texture)


def write_glb(path, vertices, normals, faces, uvs, texture, *, flip_v=False):
    """Stream an indexed GLB with one embedded sRGB base color PNG and smooth normals."""
    v, n, f, uv = _arrays(vertices, normals, faces, uvs, flip_v)
    if uv is None or texture is None:
        raise ValueError("Expected UVs and a base color texture.")
    path = Path(path)
    image = io.BytesIO()
    _rgb(texture).save(image, "PNG", compress_level=4)
    payload = image.getbuffer()
    arrays = (v, f, n, uv)
    views, size = [], 0
    for i, a in enumerate(arrays):
        views.append({"buffer": 0, "byteOffset": size, "byteLength": a.nbytes, "target": 34963 if i == 1 else 34962})
        size += a.nbytes
    views.append({"buffer": 0, "byteOffset": size, "byteLength": len(payload)})
    size += len(payload)
    accessors = [
        {"bufferView": 0, "componentType": 5126, "count": len(v), "type": "VEC3",
         "min": v.min(axis=0).tolist(), "max": v.max(axis=0).tolist()},
        {"bufferView": 1, "componentType": 5125, "count": f.size, "type": "SCALAR"},
        {"bufferView": 2, "componentType": 5126, "count": len(n), "type": "VEC3"},
        {"bufferView": 3, "componentType": 5126, "count": len(uv), "type": "VEC2"},
    ]
    doc = {
        "asset": {"version": "2.0", "generator": "3D Studio for Invoke 1.2.0 by @AdianaLoveless"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": path.stem, "mesh": 0}],
        "meshes": [{"name": path.stem, "primitives": [{
            "attributes": {"POSITION": 0, "NORMAL": 2, "TEXCOORD_0": 3}, "indices": 1, "material": 0}]}],
        "materials": [{"name": "Paint", "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.68}}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "textures": [{"sampler": 0, "source": 0}],
        "images": [{"name": "BaseColor", "bufferView": 4, "mimeType": "image/png"}],
        "buffers": [{"byteLength": size}], "bufferViews": views, "accessors": accessors,
    }
    blob = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
    blob += b" " * (-len(blob) % 4)
    pad = -size % 4
    total = 28 + len(blob) + size + pad
    if total >= 2**32:
        raise ValueError("Texture and mesh exceed the GLB file size limit.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        file.write(struct.pack("<4sIII4s", b"glTF", 2, total, len(blob), b"JSON"))
        file.write(blob)
        file.write(struct.pack("<I4s", size + pad, b"BIN\0"))
        for arr in arrays:
            file.write(memoryview(arr).cast("B"))
        file.write(payload)
        file.write(b"\0" * pad)


def render_preview(vertices, normals, faces, uvs, texture, out, *, flip_v=False):
    v, n, f, uv = _arrays(vertices, normals, faces, uvs, flip_v)
    if uv is None or texture is None:
        raise ValueError("This preview requires UVs and an embedded base color texture.")
    lib = native()
    tex = np.ascontiguousarray(_rgb(texture), np.uint8)
    data = Mesh.wrap(v, n, f)
    result = Image.new("RGB", (1792, 1024), (8, 13, 19))
    for x, y, w, h, yaw, pitch in [(0, 0, 1088, 1024, -13, 6), (1090, 0, 702, 511, 84, 5), (1090, 513, 702, 511, 169, 6)]:
        pixels = np.empty((2*h, 2*w, 3), np.uint8)
        if lib.tx_render(data, uv.ctypes.data, tex.ctypes.data, tex.shape[1], tex.shape[0],
                         np.deg2rad(yaw), np.deg2rad(pitch), pixels.ctypes.data, 2*w, 2*h):
            raise RuntimeError(lib.tx_error().decode("utf-8", "replace"))
        result.paste(Image.fromarray(pixels).resize((w, h), Image.Resampling.LANCZOS), (x, y))
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    result.save(path, "PNG", compress_level=4)


def render_glb(path, out):
    render_preview(*load_glb(path), out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    render_glb(args.mesh, args.out)
