"""CPU preview copy of a single-primitive GLB. Reads no external resources.

meshoptimizer v1.0 (see proxy_LICENSE.txt) chooses a subset of source vertices.
The viewer copy keeps the surviving positions, normal directions, UV islands,
colors and material definitions. The original export is never changed.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import io
import json
from pathlib import Path
import struct
import tempfile

import numpy as np
from PIL import Image


def _read(path):
    with path.open("rb") as f:
        magic, version, size, length, kind = struct.unpack("<4sIII4s", f.read(20))
        if (magic, version, size, kind) != (b"glTF", 2, path.stat().st_size, b"JSON") or length > 8_000_000:
            raise ValueError("Expected a GLB 2.0 file.")
        doc = json.loads(f.read(length))
        binary, kind = struct.unpack("<I4s", f.read(8))
        if kind != b"BIN\0" or f.tell() + binary != size:
            raise ValueError("Truncated GLB binary data.")
        if len(doc["buffers"]) != 1 or "uri" in doc["buffers"][0] or doc["buffers"][0]["byteLength"] > binary:
            raise ValueError("Expected one embedded GLB buffer.")
        data = memoryview(f.read(binary))
    if (len(doc["meshes"]) != 1 or len(doc["meshes"][0]["primitives"]) != 1
            or doc.get("skins") or doc.get("animations")):
        raise ValueError("A single static mesh with one primitive is required.")
    primitive = doc["meshes"][0]["primitives"][0]
    if primitive.get("mode", 4) != 4 or "indices" not in primitive or primitive.get("targets"):
        raise ValueError("Expected indexed triangles without morph targets.")

    def view(index):
        desc = doc["bufferViews"][index]
        offset, length = desc.get("byteOffset", 0), desc["byteLength"]
        if (desc.get("buffer", 0) or desc.get("extensions") or min(offset, length) < 0
                or offset + length > len(data)):
            raise ValueError("Invalid GLB buffer view.")
        return data[offset:offset + length], desc.get("byteStride")

    def get(index):
        desc = doc["accessors"][index]
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}.get(desc["type"])
        dtype = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}.get(desc["componentType"])
        if not width or not dtype or "sparse" in desc:
            raise ValueError("Unsupported GLB accessor.")
        buffer, stride = view(desc["bufferView"])
        unit = np.dtype(dtype).itemsize
        count, start = desc["count"], desc.get("byteOffset", 0)
        step = stride if stride is not None else width * unit
        if (count < 1 or start < 0 or step < width * unit or start + (count-1)*step + width*unit > len(buffer)):
            raise ValueError("Invalid GLB accessor bounds.")
        values = np.ndarray((count, width), dtype, buffer, start, (step, unit))
        if values.dtype.kind == "f" and not np.isfinite(values).all():
            raise ValueError("Non-finite GLB attribute.")
        return values

    fields = {name: get(index) for name, index in primitive["attributes"].items()}
    vertices = fields["POSITION"]
    if (vertices.shape[1] != 3 or vertices.dtype != np.float32 or len(vertices) < 3
            or any(len(array) != len(vertices) for array in fields.values())):
        raise ValueError("Inconsistent vertex array lengths or invalid positions.")
    indices = get(primitive["indices"])
    if (indices.shape[1] != 1 or indices.dtype.kind != "u" or indices.size % 3 or indices.max() >= len(vertices)):
        raise ValueError("Invalid triangle indices.")
    images = []
    for image in doc.get("images", []):
        if "uri" in image or image.get("mimeType") not in ("image/png", "image/jpeg"):
            raise ValueError("Only embedded PNG and JPEG textures are supported.")
        images.append(view(image["bufferView"])[0])
    return doc, fields, np.ascontiguousarray(indices.reshape(-1), dtype=np.uint32), images


def _simplify(fields, indices, target):
    if indices.size <= target * 3:
        return indices
    try:
        lib = ct.CDLL(str(Path(__file__).resolve().with_name("proxy_meshopt.dll")))
    except OSError as exc:
        raise RuntimeError("Missing or incompatible proxy_meshopt.dll. See proxy_build.cmd.") from exc
    simplify = lib.meshopt_simplifyWithAttributes
    ptr, size = ct.c_void_p, ct.c_size_t
    simplify.argtypes = [ptr, ptr, size, ptr, size, size, ptr, size, ptr, size, ptr,
                         size, ct.c_float, ct.c_uint, ct.POINTER(ct.c_float)]
    simplify.restype = size
    vertices = np.ascontiguousarray(fields["POSITION"])
    channels, weights = [], []
    for name, weight in (("NORMAL", .5), ("TEXCOORD_0", 8.), ("TEXCOORD_1", 8.), ("COLOR_0", 1.)):
        if name in fields:
            values = fields[name]
            if values.dtype.kind == "u":
                values = values.astype(np.float32) / np.iinfo(values.dtype).max
            channels.append(values)
            weights.extend([weight] * values.shape[1])
    attrs = np.ascontiguousarray(np.concatenate(channels, axis=1), np.float32) if channels else None
    metric = np.asarray(weights, dtype=np.float32)
    out = np.empty_like(indices)
    error = ct.c_float()
    # Default seam rules preserve discontinuities. Avoid permissive or sloppy
    # passes even if a very fragmented atlas stops above the requested target.
    count = simplify(out.ctypes.data, indices.ctypes.data, indices.size,
                     vertices.ctypes.data, len(vertices), 12,
                     attrs.ctypes.data if channels else None, 4 * len(weights),
                     metric.ctypes.data, len(weights), None, target * 3, 1., 0, ct.byref(error))
    if not count or count % 3 or count > indices.size or out[:count].max() >= len(vertices):
        raise ValueError("The proxy simplifier returned invalid mesh data.")
    reduced = _remove_folds(out[:count])
    print(f"PROXY {indices.size//3:,} to {reduced.size//3:,} triangles, appearance error {error.value:.6f}", flush=True)
    return reduced


def _remove_folds(indices):
    # A tiny closed feature can collapse to two coincident, oppositely wound
    # triangles. Drop the pair together to avoid z-fighting and four-way edges.
    triangles = indices.reshape(-1, 3)
    keys = np.sort(triangles, axis=1).view("V12").ravel()
    _, ids, counts = np.unique(keys, return_inverse=True, return_counts=True)
    if not np.any(counts == 2):
        return indices
    a, b, c = triangles.T
    parity = (a < b) ^ (b < c) ^ (c < a)
    opposite = np.bincount(ids, weights=parity) == 1
    remove = ((counts == 2) & opposite)[ids]
    return triangles[~remove].reshape(-1) if not remove.all() else indices


def _resize(data, resolution):
    with Image.open(io.BytesIO(data), formats=("PNG", "JPEG")) as tex:
        if max(tex.size) <= resolution:
            return data
        fmt = tex.format
        if tex.mode == "P":
            tex = tex.convert("RGBA" if "transparency" in tex.info else "RGB")
        tex.thumbnail((resolution, resolution), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        if fmt == "JPEG":
            tex.save(buffer, "JPEG", quality=93, subsampling=0)
        else:
            tex.save(buffer, "PNG", compress_level=4)
        print(f"PROXY {fmt} texture {tex.width} x {tex.height}", flush=True)
        return buffer.getbuffer()


def _write(path, doc, fields, indices, images, resolution):
    # Compact the original arrays without merging equal positions across UV seams.
    used, inverse = np.unique(indices, return_inverse=True)
    triangles = np.asarray(inverse, dtype="<u4").reshape(-1)
    primitive = doc["meshes"][0]["primitives"][0]
    original = doc["accessors"]
    doc["accessors"], doc["bufferViews"] = [], []
    data = bytearray()

    def add_view(blob, target=None):
        desc = {"buffer": 0, "byteOffset": len(data), "byteLength": len(blob)}
        if target is not None:
            desc["target"] = target
        doc["bufferViews"].append(desc)
        data.extend(blob)
        data.extend(b"\0" * (-len(data) % 4))
        return len(doc["bufferViews"]) - 1

    def add_accessor(array, index, name):
        desc = original[index].copy()
        desc.pop("byteOffset", None)
        desc["count"] = len(array)
        packed = np.ascontiguousarray(array)
        # glTF requires vertex attributes to start on four-byte boundaries.
        # This matters for three-channel colors stored as bytes or shorts.
        padding = -packed.strides[0] % 4
        if padding:
            packed = np.pad(packed.view(np.uint8), ((0, 0), (0, padding)))
        desc["bufferView"] = add_view(memoryview(packed).cast("B"), 34963 if name == "indices" else 34962)
        if padding:
            doc["bufferViews"][-1]["byteStride"] = packed.strides[0]
        if name == "indices":
            desc["componentType"] = 5125
        if name == "POSITION" or "min" in desc or "max" in desc:
            desc["min"] = np.atleast_1d(array.min(axis=0)).tolist()
            desc["max"] = np.atleast_1d(array.max(axis=0)).tolist()
        doc["accessors"].append(desc)
        return len(doc["accessors"]) - 1

    attrs = primitive["attributes"]
    # Use the same order as the full Studio export for simple GLB readers.
    attrs["POSITION"] = add_accessor(fields["POSITION"][used], attrs["POSITION"], "POSITION")
    primitive["indices"] = add_accessor(triangles, primitive["indices"], "indices")
    for name, values in fields.items():
        if name != "POSITION":
            attrs[name] = add_accessor(values[used], attrs[name], name)
    for image, blob in zip(doc.get("images", []), images):
        image["bufferView"] = add_view(_resize(blob, resolution))
    doc["buffers"] = [{"byteLength": len(data)}]
    payload = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
    payload += b" " * (-len(payload) % 4)
    size = 28 + len(payload) + len(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".proxy-", dir=path.parent) as scratch:
        temp = Path(scratch) / "preview.glb"
        with temp.open("wb") as f:
            f.write(struct.pack("<4sIII4s", b"glTF", 2, size, len(payload), b"JSON"))
            f.write(payload)
            f.write(struct.pack("<I4s", len(data), b"BIN\0"))
            f.write(data)
        temp.replace(path)
    return len(used), len(triangles)//3


def run(config):
    source, out = (Path(config[key]).resolve() for key in ("mesh", "out"))
    if (source == out or source.suffix.lower() != ".glb" or out.suffix.lower() != ".glb"
            or (out.exists() and out.samefile(source))):
        raise ValueError("Use separate .glb files for the full mesh and proxy.")
    target = int(config.get("target_faces", 200_000))
    resolution = int(config.get("resolution", 1536))
    if not 1 <= target <= 10_000_000 or not 1 <= resolution <= 8192:
        raise ValueError("Invalid proxy triangle target or texture size.")
    doc, fields, indices, images = _read(source)
    reduced = _simplify(fields, indices, target)
    vertices, faces = _write(out, doc, fields, reduced, images, resolution)
    print(f"RESULT {out} ({vertices:,} vertices, {faces:,} triangles, {out.stat().st_size:,} bytes)", flush=True)
    return vertices, faces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    run(json.loads(parser.parse_args().config.read_text(encoding="utf-8-sig")))
