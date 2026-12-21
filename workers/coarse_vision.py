# SPDX-License-Identifier: GPL-3.0-only
"""DINOv3-L and four-view Pixal3D conditioning in a single-process Torch worker.

Based on the DINOv3, NAF and camera conventions in ComfyUI's image_encoders and
nodes_trellis2, adapted 2026-12-21. Neighborhood attention filtering follows
valeoai/NAF (Apache 2.0). The model weights remain separate from this code.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from coarse_flow import attention, weights


def crop(path):
    """Frame one known-alpha cutout on black with 10 percent extra space."""
    with Image.open(path) as im:
        rgba = im.convert("RGBA")
    rgb = rgba.convert("RGB")
    mask = rgba.getchannel("A").point(lambda a: a if a >= 13 else 0)
    if max(rgb.size) > 1024:
        size = tuple(max(1, int(length * 1024 / max(rgb.size))) for length in rgb.size)
        rgb = rgb.resize(size, Image.Resampling.LANCZOS)
        mask = mask.resize(size, Image.Resampling.LANCZOS)
    bounds = mask.point(lambda a: 255 if a > 204 else 0).getbbox() or mask.getbbox()
    if not bounds:
        raise ValueError(f"Empty foreground in {path}. Use a visible subject with a transparent background.")
    x0, y0, x1, y1 = bounds
    half = math.ceil(int(max(x1 - x0, y1 - y0) * 1.1) / 2)
    left, top = int((x0 + x1 - 1) / 2 - half), int((y0 + y1 - 1) / 2 - half)
    box = left, top, left + 2 * half, top + 2 * half
    image = np.asarray(rgb.crop(box), dtype=np.uint16)
    alpha = np.asarray(mask.crop(box), dtype=np.uint16)
    composite = (image * alpha[:, :, None] // 255).astype(np.uint8)
    return Image.fromarray(composite).resize((1024, 1024), Image.Resampling.LANCZOS)


def image_tensor(image, size, device):
    scaled = image if size == image.width else image.resize((size, size), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.array(scaled)).permute(2, 0, 1)[None].to(device, torch.float32).div_(255)


def _image_rope(size, inv_frequency, dtype):
    line = (torch.arange(size, device=inv_frequency.device).float() + 0.5) / size * 2 - 1
    coords = torch.stack(torch.meshgrid(line, line, indexing="ij"), dim=-1).view(-1, 2)
    phase = (2 * math.pi * coords[..., None] * inv_frequency).flatten(1).repeat(1, 2)
    return phase.cos()[:, None].to(dtype), phase.sin()[:, None].to(dtype)


def _rotate(x, phases):
    """DINO and NAF pair the first and second halves of each head."""
    c, s = phases
    x1, x2 = x.chunk(2, -1)
    return x * c + torch.cat((-x2, x1), dim=-1) * s


def dino(image, w):
    # /16 patches, 4 register tokens, 24 transformer layers, 16 heads.
    width = image.shape[-1] // 16
    mean = image.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = image.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    x = ((image - mean) / std).to(w["embeddings.cls_token"].dtype)
    patches = F.conv2d(x, w["embeddings.patch_embeddings.weight"], w["embeddings.patch_embeddings.bias"], stride=16)
    x = torch.cat((w["embeddings.cls_token"][0], w["embeddings.register_tokens"][0], patches[0].flatten(1).T))
    frequencies = 100 ** (-torch.arange(16, device=x.device).float() / 16)
    phases = _image_rope(width, frequencies, x.dtype)

    for i in range(24):
        base = f"layer.{i}."

        def linear(y, name):
            return F.linear(y, w[base + name + ".weight"], w.get(base + name + ".bias"))

        h = F.layer_norm(x, (1024,), w[base + "norm1.weight"], w[base + "norm1.bias"])
        q, k, v = (linear(h, "attention." + p + "_proj").reshape(-1, 16, 64) for p in "qkv")
        q[5:] = _rotate(q[5:], phases)
        k[5:] = _rotate(k[5:], phases)
        x.addcmul_(linear(attention(q, k, v), "attention.o_proj"), w[base + "layer_scale1.lambda1"])
        h = F.layer_norm(x, (1024,), w[base + "norm2.weight"], w[base + "norm2.bias"])
        h = linear(F.gelu(linear(h, "mlp.up_proj")), "mlp.down_proj")
        x.addcmul_(h, w[base + "layer_scale2.lambda1"])
    # Both conditioning paths skip the learned affine parameters of the final norm.
    return F.layer_norm(x, (1024,))


def encode(images, path, high, device, dtype, progress):
    """Cache only image patch tokens on CPU. Delay high-resolution NAF until projection."""
    w = weights(path, "", device, dtype, skip=("naf.",))
    output = {}
    sizes = (512, 1024) if high else (512,)
    for size in sizes:
        tokens = []
        for i, image in enumerate(images):
            tokens.append(dino(image_tensor(image, size, device), w).cpu())
            progress(len(output) * len(images) + i + 1, len(images) * len(sizes))
        output[size] = torch.stack(tokens)
    return output


def _naf_branch(image, w, name, pad):
    def conv(h, prefix):
        if pad:
            h = F.pad(h, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(h, w[prefix + ".weight"], w[prefix + ".bias"])

    x = conv(image, name + ".0")
    for i in (1, 2):
        for j in (1, 2):
            layer = f"{name}.{i}."
            x = F.group_norm(x, 8, w[layer + f"norm{j}.weight"], w[layer + f"norm{j}.bias"])
            x = conv(F.silu(x, inplace=True), layer + f"conv{j}")
    return F.adaptive_avg_pool2d(x, (512, 512))


def neighborhood(q, k, v):
    """Four-head attention in 9x9 windows grouped by low-resolution patch.

    Rows are processed in small bands. A band reuses the same 81 source tokens
    for all query pixels of a patch instead of expanding all 512² windows.
    """
    low, high = k.shape[-1], q.shape[-1]
    ratio = high // low
    out = v.new_empty(4, 256, high, high)
    q = q.reshape(4, 64, low, ratio, low, ratio)

    def windows(src):
        src = F.pad(src, (4, 4, 4, 4)).reshape(4, -1, low + 8, low + 8)
        return src.unfold(2, 9, 1).unfold(3, 9, 1).permute(0, 2, 3, 4, 5, 1)

    kw, vw = windows(k), windows(v)
    for start in range(0, low, 2):
        n = min(2, low - start)
        band = slice(start, start + n)
        query = q[:, :, band].permute(0, 2, 4, 3, 5, 1).reshape(-1, ratio * ratio, 64)
        keys = kw[:, band].reshape(-1, 81, 64)
        values = vw[:, band].reshape(-1, 81, 256)
        scores = torch.bmm(query.float(), keys.float().transpose(1, 2)).mul_(1 / 8)
        y = torch.bmm(scores.softmax(-1).to(values.dtype), values)
        y = y.view(4, n, low, ratio, ratio, 256).permute(0, 5, 1, 3, 2, 4)
        out[:, :, start * ratio:(start + n) * ratio] = y.reshape(4, 256, n * ratio, high)
    return out.view(1, 1024, high, high)


def naf(image, low_map, w):
    # Pool branches separately before concatenation. At 1024 this saves 512 MiB.
    image = image.to(low_map.dtype)
    a = _naf_branch(image, w, "encoder", False)
    b = _naf_branch(image, w, "sem_encoder", True)
    phases = _image_rope(512, w["rope.periods"].float().reciprocal(), a.dtype)
    query = torch.cat((a, b), 1).view(4, 64, -1).permute(2, 0, 1)
    del a, b
    query = _rotate(query, phases).permute(1, 2, 0).reshape(1, 256, 512, 512)
    keys = F.adaptive_avg_pool2d(query, low_map.shape[-2:])
    return neighborhood(query, keys, low_map)


def camera_grid(coords, resolution, fov, index, image_size):
    """Project a Y-up grid through the front, left, back or right orbit camera."""
    x, y, z = (coords.float() / (resolution - 1) - 0.5).unbind(1)
    side, front = ((x, z), (-z, x), (-x, -z), (z, -x))[index]
    tangent = math.tan(math.radians(fov) / 2)
    distance = 0.55 / tangent
    scale = 1 / ((distance - front + 1e-8) * tangent)
    return torch.stack((side * scale, -y * scale), 1) + 1 / image_size


def sample_grid(feature_map, grid):
    # Bilinear border sampling retains out-of-frame voxels. Bound the FP32 cast.
    grid = grid.view(1, -1, 1, 2)
    chunks = [F.grid_sample(x.float(), grid, mode="bilinear", padding_mode="border", align_corners=False)
              for x in feature_map.split(64, dim=1)]
    return torch.cat(chunks, dim=1)[0, :, :, 0].T.contiguous()


def conditioning(tokens, images, path, coords, grid_resolution, fov, progress):
    """Return global image tokens and an optional per-voxel projection."""
    if len(images) == 1:
        return tokens[0], None
    device = coords.device
    shape = grid_resolution > 16
    size = 1024 if grid_resolution > 32 else 512
    patches = size // 16
    if shape:
        w = weights(path, "naf.image_encoder.", device, tokens.dtype)
    combined = torch.zeros((len(coords), 2048 if shape else 1024), device=device)
    for index, image in enumerate(images):
        features = tokens[index, 5:].T.reshape(1, 1024, patches, patches).contiguous().to(device)
        grid = camera_grid(coords, grid_resolution, fov, index, size)
        combined[:, :1024].add_(sample_grid(features, grid))
        if shape:
            high_map = naf(image_tensor(image, size, device), features, w)
            combined[:, 1024:].add_(sample_grid(high_map, grid))
            del high_map
        progress(index + 1, len(images))
    return tokens[:, :5].mean(0), combined.div_(len(images)).to(tokens.dtype)
