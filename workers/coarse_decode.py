# SPDX-License-Identifier: GPL-3.0-only
"""Single-object sparse shape decoder and flexible dual-grid mesh extraction.

Model conventions and latent statistics follow ComfyUI's ldm/trellis2/vae.py,
flexgemm.py and latent_formats.py. Adapted for staged Invoke inference 2026-12-21.
The one-cell halo in the integer keys prevents wrapped neighbors at grid edges.
"""

from __future__ import annotations

from itertools import product

import torch
import torch.nn.functional as F

from coarse_flow import weights


MEAN = (
    0.781296, 0.018091, -0.495192, -0.558457, 1.060530, 0.093252, 1.518149, -0.933218,
    -0.732996, 2.604095, -0.118341, -2.143904, 0.495076, -2.179512, -2.130751, -0.996944,
    0.261421, -2.217463, 1.260067, -0.150213, 3.790713, 1.481266, -1.046058, -1.523667,
    -0.059621, 2.220780, 1.621212, 0.877230, 0.567247, -3.175944, -3.186688, 1.578665,
)
STD = (
    5.972266, 4.706852, 5.445010, 5.209927, 5.320220, 4.547237, 5.020802, 5.444004,
    5.226681, 5.683095, 4.831436, 5.286469, 5.652043, 5.367606, 5.525084, 4.730578,
    4.805265, 5.124013, 5.530808, 5.619001, 5.103930, 5.417670, 5.269677, 5.547194,
    5.634698, 5.235274, 6.110351, 5.511298, 6.237273, 4.879207, 5.347008, 5.405691,
)


def decode_structure(path, latent, dtype):
    """Decode the structure flow to a 64³ occupancy grid, then pool to 32³."""
    w = weights(path, "struct_dec.", latent.device, dtype)

    def conv(x, name):
        return F.conv3d(x, w[name + ".weight"], w[name + ".bias"], padding=1)

    def activation(x, name):
        y = F.layer_norm(x.movedim(1, -1), (x.shape[1],), w[name + ".weight"], w[name + ".bias"])
        return F.silu(y, inplace=True).movedim(-1, 1)

    x = conv(latent.T.view(1, 8, 16, 16, 16).to(dtype), "input_layer")
    for group, count in (("middle_block", 2), ("blocks", 8)):
        for i in range(count):
            name = f"{group}.{i}."
            if name + "conv.weight" in w:
                y = conv(x, name + "conv")
                depth = x.shape[-1]
                y = y.reshape(1, -1, 2, 2, 2, depth, depth, depth)
                x = y.permute(0, 1, 5, 2, 6, 3, 7, 4).reshape(1, -1, *([depth * 2] * 3))
            else:
                y = conv(activation(x, name + "norm1"), name + "conv1")
                x = x + conv(activation(y, name + "norm2"), name + "conv2")
    grid = conv(activation(x, "out_layer.0"), "out_layer.2")
    occupied = F.max_pool3d((grid > 0).float(), 2)[0, 0].bool()
    coords = occupied.nonzero().int()
    if not len(coords):
        raise ValueError("The structure flow produced no voxels. Check the foreground mask and try another seed.")
    return coords


def _keys(xyz):
    # 12 bits per axis, including room for the 3³ neighborhood at each boundary.
    return (xyz[..., 0].long() * 4096 + xyz[..., 1]) * 4096 + xyz[..., 2]


def quantize(coords, resolution, pixal):
    """Snapping follows the training grid of the selected high-resolution flow."""
    grid = resolution // 16
    points = (coords.float() + 0.5) * ((grid - int(pixal)) / 512)
    points = points.round().int() if pixal else points.int()
    keys = torch.unique(_keys(points), sorted=True)
    return torch.stack((keys >> 24, (keys >> 12) & 4095, keys & 4095), -1).int()


class Index:
    """Sparse neighborhood index scoped to a single resolution and batch."""

    def __init__(self, coords):
        self.keys = _keys(coords)
        self.sorted, order = self.keys.sort()
        self.order = order.int()
        self.offsets = _keys(coords.new_tensor(list(product((-1, 0, 1), repeat=3))))
        self.cache = None

    def lookup(self, keys):
        pos = torch.searchsorted(self.sorted, keys, out_int32=True)
        pos.clamp_max_(len(self.sorted) - 1)
        return torch.where(self.sorted[pos] == keys, self.order[pos], -1)

    def neighbors(self, start, stop):
        return self.lookup(self.keys[start:stop, None] + self.offsets)

    def conv_batches(self, x, w, name, budget, *, cache=True):
        """Yield small output batches alongside their input row positions."""
        matrix = w[name + ".weight"].flatten(1)
        rows = _rows(x, budget)
        if cache and self.cache is None:
            self.cache = self.order.new_empty((len(x), 27))
            for start in range(0, len(x), 65536):
                self.cache[start:start + 65536] = self.neighbors(start, start + 65536)
        for start in range(0, len(x), rows):
            stop = start + rows
            idx = self.neighbors(start, stop) if self.cache is None else self.cache[start:stop]
            gathered = x[idx.clamp_min(0)]
            gathered.masked_fill_(idx[:, :, None] < 0, 0)
            values = F.linear(gathered.flatten(1), matrix, w[name + ".bias"])
            del gathered
            yield slice(start, stop), values

    def conv(self, x, w, name, budget, *, cache=True):
        result = x.new_empty((len(x), len(w[name + ".weight"])))
        for region, values in self.conv_batches(x, w, name, budget, cache=cache):
            result[region] = values
        return result


def _rows(x, budget):
    return max(1, min(65536, budget // (27 * x.shape[1] * x.element_size())))


def _linear(x, w, name):
    return F.linear(x, w[name + ".weight"], w[name + ".bias"])


def _norm(x, w, name):
    return F.layer_norm(x, (x.shape[-1],), w[name + ".weight"], w[name + ".bias"], 1e-6)


def _check_subdivision(parents, points, channels, bytes_per_channel, free_mib):
    """Conservatively budget both sides of one upsampling level.

    Parents hold a feature matrix and the cached 27-neighbor index. Children
    have half as many channels plus residuals and sparse coordinates. The
    final layer directly emits seven channels and never caches its neighbors.
    """
    if not free_mib:
        return
    parent = parents * (channels * bytes_per_channel + 128)
    skip = channels // 8
    scatter = parent + points * ((channels // 2 + skip) * bytes_per_channel + 20)
    decoded = 7 if channels == 128 else channels // 2
    index = 32 if channels == 128 else 140
    residual = points * ((channels // 2 + skip + decoded) * bytes_per_channel + index)
    required = max(scatter, residual) / 2**20 + 900
    if required > free_mib:
        raise RuntimeError(
            f"COARSE_LIMIT Base mesh subdivision needs about {required:,.0f} MiB for {points:,} active voxels. "
            f"{free_mib:,} MiB is available. Lower the base mesh resolution or free GPU memory."
        )


def children(coords, subdiv, *, channels=0, free_mib=0):
    """Child tensor order is x as the least-significant bit, then y and z."""
    mask = subdiv.flatten() > 0
    if free_mib:
        _check_subdivision(len(coords), int(mask.sum()), channels, subdiv.element_size(), free_mib)
    flat = mask.nonzero().flatten()
    if not len(flat):
        raise ValueError("The shape decoder predicted an empty surface. Check the input and seed.")
    xyz = coords[flat >> 3].mul_(2)
    for axis in range(3):
        xyz[:, axis].add_(((flat >> axis) & 1).int())
    return xyz, flat


def _scatter(index, x, flat, w, name, budget):
    """Gather only active children of each tile of the 8-way parent convolution.

    At 1024 a detailed mesh can have over two million parent voxels. Keeping
    their full convolution would otherwise require a single 2+ GiB allocation.
    """
    width = len(w[name + ".conv1.bias"]) // 8
    out = x.new_empty((len(flat), width))
    rows = _rows(x, budget)
    # nonzero() produces sorted flat indices. One host read supplies all tile
    # boundaries, so each batch of the convolution can stay asynchronous.
    starts = torch.arange(0, len(x) + rows, rows, device=x.device) * 8
    bounds = torch.searchsorted(flat, starts).tolist()
    for part, (region, values) in enumerate(index.conv_batches(x, w, name + ".conv1", budget)):
        lo, hi = bounds[part:part + 2]
        if lo != hi:
            selected = values.view(-1, width)[flat[lo:hi] - 8 * region.start]
            out[lo:hi] = F.silu(F.layer_norm(selected, (width,), eps=1e-6), inplace=True)
    return out


def _finish(index, x, skip, w, name, budget, output):
    """Fuse the last residual path, output normalization and seven-channel head."""
    out = x.new_empty((len(x), 7))
    for region, values in index.conv_batches(x, w, name + ".conv2", budget, cache=False):
        values.view(len(values), skip.shape[1], -1).add_(skip[region, :, None])
        h = F.layer_norm(values, (values.shape[1],))
        out[region] = F.linear(h, output["weight"], output["bias"])
    return out


def decode_surface(path, coords, latent, dtype, budget, progress, *, coords_only=False, free_mib=0):
    """Decode four subdivisions, releasing each level's weights and neighbor map."""
    device = coords.device
    latent = latent * latent.new_tensor(STD) + latent.new_tensor(MEAN)
    w = weights(path, "shape_dec.from_latent.", device, dtype)
    x = F.linear(latent.to(dtype), w["weight"], w["bias"])
    index = Index(coords)
    for level, count in enumerate((4, 16, 8, 4)):
        w = weights(path, f"shape_dec.blocks.{level}.", device, dtype)
        for i in range(count):
            h = index.conv(x, w, f"{i}.conv", budget)
            # Keep only one small MLP activation in memory even at the highest level.
            for start in range(0, len(x), 32768):
                region = slice(start, start + 32768)
                z = _linear(_norm(h[region], w, f"{i}.norm"), w, f"{i}.mlp.0")
                x[region].add_(_linear(F.silu(z, inplace=True), w, f"{i}.mlp.2"))
                del z
            del h
        name = str(count)
        coords, flat = children(coords, _linear(x, w, name + ".to_subdiv"),
                                channels=x.shape[1], free_mib=free_mib)
        progress(level + 1, len(coords))
        if level == 3 and coords_only:
            # Only the active point set is needed to seed the cascade. The
            # residual convolutions below cannot change those coordinates.
            return coords
        skip = x.reshape(len(x) * 8, -1)[flat]
        for start in range(0, len(x), 32768):
            region = slice(start, start + 32768)
            x[region] = F.silu(_norm(x[region], w, name + ".norm1"), inplace=True)
        if level == 3 and x.is_cuda:
            torch.cuda.empty_cache()
        x = _scatter(index, x, flat, w, name, budget)
        del index, flat
        index = Index(coords)
        if level == 3:
            output = weights(path, "shape_dec.output_layer.", device, dtype)
            return coords, _finish(index, x, skip, w, name, budget, output)
        x = index.conv(x, w, name + ".conv2", budget)
        x.view(len(x), skip.shape[1], -1).add_(skip[:, :, None])
        del skip, w


def mesh(coords, decoded, resolution, pixal):
    """Turn intersecting primal edges into split dual quads in glTF coordinates."""
    vertices = coords.float().add_(2 * decoded[:, :3].sigmoid() - 0.5).div_(resolution).sub_(0.5)
    if not pixal:
        vertices = torch.stack((vertices[:, 0], vertices[:, 2], -vertices[:, 1]), dim=1)
    splits = F.softplus(decoded[:, 6])
    index = Index(coords)
    offsets = _keys(coords.new_tensor((
        ((0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)),
        ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)),
        ((0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)),
    )))
    triangles = []
    for start in range(0, len(coords), 131072):
        i, axis = (decoded[start:start + 131072, 3:6] > 0).nonzero(as_tuple=True)
        quad = index.lookup(index.keys[i + start, None] + offsets[axis])
        quad = quad[(quad >= 0).all(1)]
        scores = splits[quad]
        diagonal = scores[:, 0] * scores[:, 2] > scores[:, 1] * scores[:, 3]
        halves = torch.where(diagonal[:, None], quad[:, [0, 1, 2, 0, 2, 3]], quad[:, [0, 1, 3, 3, 1, 2]])
        triangles.append(halves.reshape(-1, 3).cpu())
    faces = torch.cat(triangles)
    if not len(faces) or not torch.isfinite(vertices).all():
        raise ValueError("No valid mesh surface was found. Check the cutout and try another seed.")
    return vertices.cpu().contiguous().numpy(), faces.int().contiguous().numpy()
