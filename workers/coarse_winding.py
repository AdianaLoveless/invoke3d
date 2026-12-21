# SPDX-License-Identifier: GPL-3.0-only
"""Orient paired triangles from an unsigned dual-grid decoder, entirely on CPU.

Each predicted edge records whether it intersects the surface but carries no
inside/outside bit. The decoder's three fixed quad orders otherwise bias patch
normals toward the same three axes. Direct3D uses these normals for camera weights.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, sparse


def _density(vertices):
    """Estimate the exterior using a temporary low-resolution volume."""
    lo, hi = vertices.min(0), vertices.max(0)
    # Tiny objects need larger proxy voxels so that sparsely sampled points
    # still form a closed shell. Large model outputs use the full 192³ grid.
    grid = min(192, max(24, int(np.sqrt(len(vertices) / 4)) + 9))
    scale = (grid - 9) / max(float((hi - lo).max()), 1e-8)
    shift = (grid - 1) * 0.5 - (lo + hi) * (0.5 * scale)
    mask = np.zeros((grid, grid, grid), dtype=bool)
    for start in range(0, len(vertices), 250000):
        xyz = np.rint(vertices[start:start + 250000] * scale + shift).astype(np.int32)
        mask[tuple(xyz.T)] = True
    # Bridge small cracks only in the orientation proxy. The real positions and
    # openings stay unchanged. Increase clearance when the main volume leaks.
    shell = ndimage.binary_dilation(mask, iterations=2)
    for radius in range(2, 5):
        volume = ndimage.binary_fill_holes(shell)
        if radius == 4 or volume.sum() >= shell.sum() * 1.1:
            break
        shell = ndimage.binary_dilation(shell)
    density = ndimage.gaussian_filter(volume.astype(np.float32), radius * 0.725)
    return density, scale, shift


def _links(faces, vertex_count):
    """Find unique manifold links, excluding the internal quad diagonals."""
    first, second = faces[::2], faces[1::2]
    a, b, third = first.T
    diagonal = second[:, 0] == a
    c = np.where(diagonal, third, second[:, 2])
    d = np.where(diagonal, second[:, 2], third)
    keys = np.empty((len(first), 4), dtype=np.int64)
    directions = np.empty_like(keys, dtype=bool)
    for edge, (u, v) in enumerate(((a, b), (b, c), (c, d), (d, a))):
        keys[:, edge] = np.minimum(u, v).astype(np.int64) * vertex_count + np.maximum(u, v)
        directions[:, edge] = u < v
    del c, d, diagonal
    order = np.argsort(keys.ravel(), kind="stable").astype(np.int32)
    ordered = keys.ravel()[order]
    del keys
    change = np.r_[True, ordered[:-1] != ordered[1:], True]
    del ordered
    pairs = np.flatnonzero(change[:-2] & ~change[1:-1] & change[2:])
    left, right = order[pairs], order[pairs + 1]
    senses = directions.ravel()
    return left // 4, right // 4, senses[left] == senses[right]


def _propagate(normals, score, faces, vertex_count):
    """Smooth votes across compatible neighbors without crossing sharp folds.

    A shared edge traversed in the same direction requires opposite flip votes.
    Open, overlapping or non-orientable areas cannot safely share one global sign.
    """
    u, v, reverse = _links(faces, vertex_count)
    if not len(u):
        return score
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-20)[:, None]
    strength = np.empty(len(u), dtype=np.float32)
    for start in range(0, len(u), 125000):
        batch = slice(start, start + 125000)
        strength[batch] = (normals[u[batch]] * normals[v[batch]]).sum(axis=1)
    strength[reverse] *= -1
    np.maximum(strength, 0, out=strength)
    strength **= 2
    strength[reverse] *= -1
    graph = sparse.coo_matrix((strength, (u, v)), shape=(len(score), len(score))).tocsr()
    del strength, u, v, reverse
    graph = graph + graph.T
    scale = 1 / np.maximum(0.1, np.asarray(abs(graph).sum(axis=1)).ravel())
    votes = score
    for _ in range(15):
        votes = 0.1 * score + 0.9 * (graph @ votes) * scale
    return votes


def orient(vertices, faces):
    """Correct winding in place, preserving vertex positions and triangle order."""
    if not len(faces) or len(faces) % 2:
        raise ValueError("Expected a nonempty dual-grid surface of paired triangles.")
    density, scale, shift = _density(vertices)
    grid = density.shape[0]
    density = density.ravel()
    count = len(faces) // 2
    normals = np.empty((count, 3), dtype=np.float32)
    score = np.empty(count, dtype=np.float32)
    for start in range(0, count, 125000):
        region = slice(start, start + 125000)
        triangles = faces[2 * start:2 * (start + 125000)]
        a, b, c = vertices[triangles].transpose(1, 0, 2)
        area = np.cross(b - a, c - a)
        n = area[::2] + area[1::2]
        normals[region] = n
        center = a + b + c
        xyz = np.rint((center[::2] + center[1::2]) * (scale / 6) + shift).astype(np.int32)
        ix = (xyz[:, 0] * grid + xyz[:, 1]) * grid + xyz[:, 2]
        score[region] = sum(n[:, axis] * (density[ix - step] - density[ix + step])
                            for axis, step in enumerate((grid**2, grid, 1)))
    del density
    votes = _propagate(normals, score, faces, len(vertices))
    for start in range(0, count, 125000):
        region = faces[2 * start:2 * (start + 125000)]
        flip = (votes[start:start + 125000] < 0).repeat(2)
        region[flip] = region[flip][:, [0, 2, 1]]
