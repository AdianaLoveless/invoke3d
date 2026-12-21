"""Check the actual untextured GLB emitted by mesh_worker.py, using NumPy and the standard library.

The JSON report records vertex, face and unique undirected edge counts as
vertices, faces and edges. open_edges have one use, nonmanifold_edges have
more than two, and orientation_errors have exactly two uses in the same
direction. bad_edges is their disjoint sum. degenerate_faces counts collapsed
triangles. closed requires two uses per edge. winding_consistent checks that
paired edges run in opposite directions. watertight requires both tests and
zero collapsed faces. This edge audit cannot certify a single component,
outward normals, printability, or freedom from self-intersections.
"""
from __future__ import annotations

import argparse
import json
import mmap
from pathlib import Path
import struct

import numpy as np


# 64 MiB for packed edge keys even at the full, uncapped mesh density.
# The geometry and edge passes run sequentially, after the native mesh is freed.
_KEY_LIMIT = 8 * 1024**2
_VERTEX_LIMIT = 48 * 1024**2
_CHUNK = 128 * 1024


def _layout(file):
    magic, version, length, js, kind = struct.unpack("<4sIII4s", file.read(20))
    if (magic, version, kind) != (b"glTF", 2, b"JSON") or js > 4 * 1024**2:
        raise ValueError("Expected the plain GLB produced by the 3D Studio mesh worker.")
    doc = json.loads(file.read(js))
    size, kind = struct.unpack("<I4s", file.read(8))
    binary = file.tell()
    if kind != b"BIN\0" or binary+size != length or file.seek(0, 2) != length:
        raise ValueError("Invalid GLB buffer length.")
    if len(doc["meshes"]) != 1 or len(doc["meshes"][0]["primitives"]) != 1:
        raise ValueError("Expected a single mesh primitive.")
    prim = doc["meshes"][0]["primitives"][0]
    if prim.get("mode", 4) != 4 or "TEXCOORD_0" in prim["attributes"]:
        raise ValueError("Audit the plain triangle mesh before splitting UV seams.")

    def read(index, form, code, width):
        acc = doc["accessors"][index]
        view = doc["bufferViews"][acc["bufferView"]]
        n = acc["count"]
        start, space = view.get("byteOffset", 0), view["byteLength"]
        skip = acc.get("byteOffset", 0)
        if (acc["type"] != form or acc["componentType"] != code or n <= 0
                or "sparse" in acc or view.get("buffer", 0) != 0 or view.get("byteStride", width) != width
                or min(start, space, skip) < 0 or skip+n*width > space or start+space > size):
            raise ValueError("Unsupported or truncated mesh buffer.")
        return binary + start + skip, n

    vertices, nv = read(prim["attributes"]["POSITION"], "VEC3", 5126, 12)
    indices, count = read(prim["indices"], "SCALAR", 5125, 4)
    if count % 3:
        raise ValueError("Incomplete triangle in the GLB.")
    return vertices, nv, indices, count//3


def _triangles(file, offset, count, block=_CHUNK):
    for start in range(0, count, block):
        # Opening a fresh read-only mmap can reset the Windows file position.
        file.seek(offset+12*start)
        n = min(block, count-start)
        yield np.fromfile(file, dtype="<u4", count=3*n).reshape(n, 3)


def _collapsed(file, offset, nv, indices, nf):
    # Read small vertex tables directly. For larger ones, release the file
    # mapping between chunks to avoid retaining all referenced pages.
    small = nv * 12 <= _VERTEX_LIMIT
    if small:
        file.seek(offset)
        vertices = np.fromfile(file, dtype="<f4", count=3*nv).reshape(nv, 3)
    count = 0
    for tri in _triangles(file, indices, nf, _CHUNK if small else 4096):
        if tri.max() >= nv:
            raise ValueError("Triangle index outside the saved GLB vertex table.")
        if small:
            xyz = vertices[tri]
        else:
            with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
                xyz = np.ndarray((nv, 3), dtype="<f4", buffer=data, offset=offset)[tri]
        if not np.isfinite(xyz).all():
            raise ValueError("The saved mesh contains nonfinite vertex coordinates.")
        a, b, c = xyz.astype(np.float64).transpose(1, 0, 2)
        normal = np.cross(b-a, c-a)
        count += int(np.count_nonzero(np.einsum("ij,ij->i", normal, normal) < 1e-31))
    return count


def _groups(keys):
    """Count unique, open, overused and identically directed paired edges."""
    count = len(keys)
    if not count:
        return 0, 0, 0, 0
    keys.sort()
    # One low bit holds direction. adjacent[i] means that the i-th edge
    # belongs to the group starting at or before i-1.
    adjacent = np.zeros(count+2, dtype=bool)
    for i in range(0, count-1, _CHUNK):
        j = min(i+_CHUNK, count-1)
        adjacent[i+1:j+1] = (keys[i:j] ^ keys[i+1:j+1]) < 2
    unique = count - int(np.count_nonzero(adjacent))
    singles = pairs = wrong = 0
    for i in range(0, count, _CHUNK):
        j = min(i+_CHUNK, count)
        first = ~adjacent[i:j]
        singles += int(np.count_nonzero(first & ~adjacent[i+1:j+1]))
        pair = first & adjacent[i+1:j+1] & ~adjacent[i+2:j+2]
        if j == count:
            pair = pair[:-1]
            j -= 1
        pairs += int(np.count_nonzero(pair))
        wrong += int(np.count_nonzero(pair & (keys[i:j] == keys[i+1:j+1])))
    return unique, singles, unique-singles-pairs, wrong


def _edges(file, indices, nf):
    """Partition oversized meshes by an invertible hash of the unsigned edge.

    Both directions of an edge always land together. Rescanning a GLB for
    oversized buckets avoids temporary sort files and unbounded dictionaries.
    """
    buf = np.empty(min(3*nf, _KEY_LIMIT), dtype=np.uint64)

    def scan(mask, bucket):
        used, repeated = 0, None
        for tri in _triangles(file, indices, nf):
            for axis in range(3):
                a, b = tri[:, axis], tri[:, (axis+1) % 3]
                key = np.minimum(a, b).astype(np.uint64) << 32
                key |= np.maximum(a, b).astype(np.uint64) << 1
                key |= a > b
                if mask:
                    # Mix both endpoints so regular triangle grids also split evenly.
                    code = key >> 1
                    code ^= code >> 31
                    code *= np.uint64(0x9E3779B185EBCA87)
                    code ^= code >> 32
                    key = key[(code & mask) == bucket]
                if not len(key):
                    continue
                if repeated is not None or used+len(key) > len(buf):
                    # A single overused edge may itself exceed the memory
                    # budget. It contributes exactly one overused group.
                    if repeated is None:
                        repeated = key[0]
                        if used and ((buf[:used].min() ^ repeated) >= 2 or (buf[:used].max() ^ repeated) >= 2):
                            return None
                    if np.any((key ^ repeated) >= 2):
                        return None
                    continue
                buf[used:used+len(key)] = key
                used += len(key)
        return (1, 0, 1, 0) if repeated is not None else _groups(buf[:used])

    buckets = 1
    while 3*nf > len(buf)*buckets:
        buckets *= 2
    work = [(buckets-1, i) for i in range(buckets)]
    total = [0, 0, 0, 0]
    while work:
        mask, bucket = work.pop()
        result = scan(mask, bucket)
        if result is None:
            split = 2*mask+1
            work.extend([(split, bucket), (split, bucket+mask+1)])
        else:
            total = [x+y for x, y in zip(total, result)]
    return total


def audit_glb(path, report_path=None):
    """Return counts for a plain mesh GLB, optionally recording them as JSON."""
    path = Path(path).resolve()
    if report_path is not None and Path(report_path).resolve() == path:
        raise ValueError("The mesh and audit report must have different paths.")
    with path.open("rb") as file:
        offset, nv, indices, nf = _layout(file)
        collapsed = _collapsed(file, offset, nv, indices, nf)
        edges, opened, overused, wrong = _edges(file, indices, nf)
    closed = edges > 0 and opened == 0 and overused == 0
    result = dict(vertices=nv, faces=nf, edges=edges, open_edges=opened, nonmanifold_edges=overused,
                  orientation_errors=wrong, bad_edges=opened+overused+wrong, degenerate_faces=collapsed,
                  closed=closed, winding_consistent=wrong == 0, watertight=closed and not wrong and not collapsed)
    if report_path is not None:
        target = Path(report_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--out")
    args = parser.parse_args()
    print(json.dumps(audit_glb(args.mesh, args.out), indent=2))
