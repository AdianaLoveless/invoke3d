"""Chunked sparse Surface Nets extraction for Direct3D SDF patches.

Only an index at patch resolution is dense. Gather a one-sample halo from
adjacent patches, place each cell vertex at the mean of its zero crossings,
then join the four cells sharing a crossed edge. No dense 1536³ volume.
"""
from __future__ import annotations

import torch


def _vertices(field, patches, size, patch, chunk):
    device = field.device
    grid = size // patch
    # An extra row of -1 sentinels on each outer plane makes +1 lookups safe.
    table = torch.full((grid + 1,) * 3, -1, device=device, dtype=torch.int32)
    table[tuple(patches.long().T)] = torch.arange(len(patches), dtype=torch.int32, device=device)
    axis = torch.arange(patch + 1, dtype=torch.int32, device=device)
    halo = torch.cartesian_prod(axis, axis, axis)
    neighbors = halo // patch
    local = halo % patch
    offset = (local[:, 0] * patch + local[:, 1]) * patch + local[:, 2]
    corners = torch.tensor([(i >> 2, (i >> 1) & 1, i & 1) for i in range(8)],
                           device=device, dtype=torch.float32)
    edge_a, edge_b = torch.tensor([(i, i + bit) for bit in (4, 2, 1) for i in range(8)
                                   if not (i & bit)], device=device).T
    start, delta = corners[edge_a], corners[edge_b] - corners[edge_a]
    keys, points, signs = [], [], []
    for xyz in patches.int().split(chunk):
        owner = table[tuple((xyz[:, None] + neighbors).unbind(-1))]
        sample = field[(owner.clamp_min(0) * patch**3 + offset).long()]
        available = (owner >= 0) & ((xyz[:, None] * patch + halo) < size - 1).all(2)
        sample.masked_fill_(~available, torch.nan)
        volume = sample.view(-1, patch + 1, patch + 1, patch + 1)
        # NaN propagates to min/max, excluding cells with any missing sample.
        cells = volume.unfold(1, 2, 1).unfold(2, 2, 1).unfold(3, 2, 1).reshape(-1, 8)
        lo, hi = torch.aminmax(cells, dim=1)
        active = ((lo < 0) & (hi >= 0)).nonzero().flatten()
        if not len(active):
            continue
        values = cells[active]
        a, b = values[:, edge_a], values[:, edge_b]
        cross = (a < 0) != (b < 0)
        t = torch.where(cross, a / (a - b), 0)
        lerp = start + t.unsqueeze(-1) * delta
        center = (lerp * cross.unsqueeze(-1)).sum(1) / cross.sum(1, keepdim=True)
        cell = xyz[active // patch**3].long() * patch
        cell += torch.stack((active // patch**2 % patch, active // patch % patch, active % patch), 1)
        points.append(cell.float() + center)
        signs.append(values[:, [0, 4, 2, 1]] < 0)
        keys.append((cell[:, 0] * size + cell[:, 1]) * size + cell[:, 2])
    if not keys:
        raise ValueError("No surface crosses the requested Direct3D SDF level")
    return torch.cat(keys), torch.cat(points), torch.cat(signs)


def _triangles(keys, points, signs, size):
    ordered, permutation = torch.sort(keys)
    strides = (size * size, size, 1)
    triangles = []
    for axis in range(3):
        b, c = strides[(axis + 1) % 3], strides[(axis + 2) % 3]
        offsets = keys.new_tensor([b, b + c, c])
        valid = (keys // b % size > 0) & (keys // c % size > 0)
        crossing = valid & (signs[:, 0] != signs[:, axis + 1])
        for row in crossing.nonzero().flatten().split(262_144):
            wanted = keys[row, None] - offsets
            hit = torch.searchsorted(ordered, wanted).clamp_max_(len(keys) - 1)
            complete = (ordered[hit] == wanted).all(1)
            quad = torch.cat([row[:, None], permutation[hit]], 1)[complete]
            if not len(quad):
                continue
            # +axis is outward when the edge begins inside the object.
            quad = torch.where(signs[quad[:, :1], 0], quad, quad[:, [0, 3, 2, 1]])
            p = points[quad]
            short = (p[:, 0] - p[:, 2]).square().sum(1) <= (p[:, 1] - p[:, 3]).square().sum(1)
            quad = torch.where(short[:, None], quad, quad.roll(-1, 1))
            triangles.append(quad[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3).int())
    if not triangles:
        raise ValueError("Direct3D surface has no complete quads")
    return torch.cat(triangles)


@torch.inference_mode()
def surface_nets(sdf, coords, resolution, patch_size=8, threshold=0.0, *, chunk=1024):
    """Return vertices in the normalized voxel frame and outward-wound int32 faces."""
    if len(coords) != len(sdf) or not len(coords) or sdf.shape[1] != patch_size**3:
        raise ValueError("Expected one complete SDF patch per coordinate")
    field = sdf.float().reshape(-1)
    if threshold:
        field = field - threshold
    keys, points, signs = _vertices(field, coords, resolution, patch_size, chunk)
    faces = _triangles(keys, points, signs, resolution)
    used = torch.zeros(len(points), dtype=torch.bool, device=points.device)
    used[faces.reshape(-1)] = True
    remap = used.cumsum(0, dtype=torch.int32) - 1
    return points[used].div_(resolution - 1).sub_(0.5), remap[faces]
