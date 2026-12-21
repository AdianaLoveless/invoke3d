# SPDX-License-Identifier: GPL-3.0-only
"""Single-object TRELLIS.2 / Pixal3D flow inference with the local ConvRot weights.

Implements the model and schedule described in ComfyUI's ldm/trellis2/model.py,
model_sampling.py and sampler nodes, adapted for the Invoke worker, 2026-12-21.
No execution engine, graph, model manager or custom CUDA extension is required.
"""

from __future__ import annotations

import json
import math

from safetensors import safe_open
import torch
import torch.nn.functional as F


def weights(path, prefix, device, dtype, *, skip=(), expand=False):
    """Map only one phase. In particular the unused texture flow never enters RAM."""
    result = {}
    if expand:
        transform = regular_hadamard(device, torch.float32)
    with safe_open(str(path), framework="pt", device="cpu") as archive:
        for key in archive.keys():
            if not key.startswith(prefix) or key.startswith(skip):
                continue
            value = archive.get_tensor(key)
            if key.endswith(".comfy_quant"):
                meta = json.loads(bytes(value.tolist()))
                if (meta.get("format") != "int8_tensorwise" or not meta.get("convrot")
                        or meta.get("convrot_groupsize") != 256):
                    raise ValueError(f"Expected INT8 ConvRot groups of 256 in {path}, got {meta}.")
                continue
            if expand and value.dtype == torch.int8:
                # Unrotate one matrix at a time, keeping the checkpoint memory
                # mapped. This removes the per-step activation rotation.
                scale = archive.get_tensor(key + "_scale").to(device)
                q = value.to(device=device, dtype=torch.float32).reshape(-1, 256)
                value = (q @ transform).reshape_as(value).mul_(scale).to(dtype)
                del q
            elif value.is_floating_point() and not key.endswith(".weight_scale"):
                value = value.to(device=device, dtype=dtype)
            else:
                value = value.to(device=device)
            result[key[len(prefix):]] = value
    if not result:
        raise ValueError(f"Missing {prefix or 'model'} weights in {path}.")
    return result


def regular_hadamard(device, dtype):
    """ConvRot uses the regular, symmetric order-4 kernel, repeated four times."""
    h = torch.ones((4, 4), dtype=dtype, device=device)
    h = (h - 2 * torch.eye(4, dtype=dtype, device=device).flip(1)) / 2
    h16 = torch.kron(h, h)
    return torch.kron(h16, h16)


def rotate_pairs(x, phases):
    """Apply rotary position encoding to adjacent channel pairs in each head."""
    c, s = phases
    first, second = x.float().reshape(*x.shape[:-1], -1, 2).unbind(-1)
    return torch.stack((first * c - second * s, first * s + second * c), -1).flatten(-2).to(x.dtype)


def rotary_grid(coords):
    frequencies = 10000 ** (-torch.arange(21, device=coords.device, dtype=torch.float32) / 21)
    phases = (coords.float()[..., None] * frequencies).flatten(1)
    phases = F.pad(phases, (0, 1))[:, None, :]
    return phases.cos(), phases.sin()


def attention(q, k, v):
    """Attention for unpadded tokens [N, heads, channels]. Bound fallback workspaces."""
    q, k, v = (x.transpose(0, 1).unsqueeze(0) for x in (q, k, v))
    # Recent Torch CUDA builds support efficient attention for these head widths.
    # Do not let a fallback create a quadratic score matrix for the high-res grid.
    if q.is_cuda and q.shape[2] * k.shape[2] > 2**21:
        from torch.nn.attention import SDPBackend, sdpa_kernel
        try:
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
                y = F.scaled_dot_product_attention(q, k, v)
            return y.squeeze(0).transpose(0, 1).flatten(1)
        except RuntimeError as exc:
            if "no available kernel" not in str(exc).lower():
                raise
    rows = max(1, (2**24) // (k.shape[1] * k.shape[2]))
    y = torch.cat([F.scaled_dot_product_attention(chunk, k, v)
                   for chunk in q.split(rows, dim=2)], dim=2)
    return y.squeeze(0).transpose(0, 1).flatten(1)


class Flow:
    """The dense structure and sparse shape DiTs share a single-token-list layout."""

    def __init__(self, path, name, coords, dtype, expand=False):
        self.device = coords.device
        self.dtype = dtype
        self.w = weights(path, f"model.{name}.", self.device, dtype, expand=expand)
        self.h = regular_hadamard(self.device, dtype)
        self.phases = rotary_grid(coords)
        self.projected = "blocks.0.cross_attn.proj_linear.weight" in self.w
        self.use_int_mm = hasattr(torch, "_int_mm")
        self.frequencies = torch.arange(128, device=self.device).float().mul_(-math.log(10000) / 128).exp_()

    def _quant_linear(self, x, weight, scale, bias):
        # Rotate activations instead of expanding 1.3 GiB of weights into BF16.
        x = (x.reshape(-1, 256) @ self.h).reshape_as(x)
        if self.use_int_mm:
            magnitude = (x.abs().amax(1, keepdim=True).float() / 127).clamp_min_(1e-30)
            quant = (x / magnitude.to(x.dtype)).round_().clamp_(-128, 127).to(torch.int8)
            # cuBLAS INT8 kernels require aligned M for arbitrary sparse lengths.
            quant = F.pad(quant, (0, 0, 0, (-len(quant)) % 32))
            try:
                result = torch._int_mm(quant, weight.T.contiguous())[:len(x)]
            except RuntimeError as exc:
                if isinstance(exc, torch.OutOfMemoryError):
                    raise
                # Some Torch/device combinations lack the INT8 matrix kernel.
                self.use_int_mm = False
                print("[Coarse] Using floating-point products with streamed INT8 weights.", flush=True)
            else:
                return result.float().mul_(magnitude).mul_(scale.T).add_(bias).to(x.dtype)
        return F.linear(x, weight.to(x.dtype)).float().mul_(scale.T).add_(bias).to(x.dtype)

    def linear(self, x, name):
        w, b = self.w[name + ".weight"], self.w[name + ".bias"]
        if w.dtype != torch.int8:
            return F.linear(x, w, b)
        scale = self.w[name + ".weight_scale"]
        if x.shape[0] <= 4096:
            return self._quant_linear(x, w, scale, b)
        out = x.new_empty((len(x), len(w)))
        for start in range(0, len(x), 4096):
            out[start:start + 4096] = self._quant_linear(x[start:start + 4096], w, scale, b)
        return out

    def _attention(self, name, x, context=None):
        if context is None:
            q, k, v = self.linear(x, name + ".to_qkv").reshape(-1, 3, 12, 128).unbind(1)
        else:
            q = self.linear(x, name + ".to_q").reshape(-1, 12, 128)
            k, v = self.linear(context, name + ".to_kv").reshape(-1, 2, 12, 128).unbind(1)
        q = F.rms_norm(q, (128,)) * self.w[name + ".q_rms_norm.gamma"]
        k = F.rms_norm(k, (128,)) * self.w[name + ".k_rms_norm.gamma"]
        if context is None:
            q = rotate_pairs(q, self.phases)
            k = rotate_pairs(k, self.phases)
        y = attention(q, k, v)
        return self.linear(y, name + ".to_out")

    def __call__(self, x, sigma, context, projection):
        phase = (sigma * 1000).to(self.dtype).float() * self.frequencies
        t = torch.cat((phase.cos(), phase.sin())).to(self.dtype)[None, :]
        t = self.linear(F.silu(self.linear(t, "t_embedder.mlp.0")), "t_embedder.mlp.2")
        t = self.linear(F.silu(t), "adaLN_modulation.1")
        x = self.linear(x.to(self.dtype), "input_layer")
        for idx in range(30):
            block = f"blocks.{idx}."
            shift, scale, gate, mlp_shift, mlp_scale, mlp_gate = (self.w[block + "modulation"] + t).chunk(6, -1)
            h = torch.addcmul(shift, F.layer_norm(x, (1536,), eps=1e-6), 1 + scale)
            h = self._attention(block + "self_attn", h)
            x = torch.addcmul(x, h, gate)
            h = F.layer_norm(x, (1536,), self.w[block + "norm2.weight"], self.w[block + "norm2.bias"], 1e-6)
            if self.projected:
                h = self._attention(block + "cross_attn.cross_attn_block", h, context)
                # A zero projection still contributes the linear layer bias.
                if projection is None:
                    h.add_(self.w[block + "cross_attn.proj_linear.bias"])
                else:
                    h.add_(self.linear(projection, block + "cross_attn.proj_linear"))
            else:
                h = self._attention(block + "cross_attn", h, context)
            x.add_(h)
            for chunk in x.split(4096):
                h = torch.addcmul(mlp_shift, F.layer_norm(chunk, (1536,), eps=1e-6), 1 + mlp_scale)
                h = F.gelu(self.linear(h, block + "mlp.mlp.0"), approximate="tanh")
                chunk.addcmul_(self.linear(h, block + "mlp.mlp.2"), mlp_gate)
        return self.linear(F.layer_norm(x, (1536,)), "out_layer").float()


def shifted(t, shift):
    return shift * t / (1 + (shift - 1) * t)


def schedule(steps, stage):
    """Reproduce the two normal schedules and the simple cascade schedule."""
    shift = 5 if stage == "structure_model" else 3
    table = shifted(torch.arange(1, 1001) / 1000, shift)
    if stage == "img2shape":
        sigmas = table[[-1 - int(i * (1000 / steps)) for i in range(steps)]]
    else:
        times = torch.linspace(table[-1] * 1000, table[0] * 1000, steps)
        sigmas = shifted(times / 1000, shift)
    return F.pad(sigmas, (0, 1))


def sample(path, stage, coords, context, projection, dtype, seed, steps, progress, free_mib=0):
    """Euler flow sampling. Run the two CFG predictions sequentially."""
    structure = stage == "structure_model"
    # CFGOverride is applied *before* the structure shift patch in the workflow.
    cutoff = shifted(1 - (0.667 if structure else 0.769), 3)
    multiplier = 0.7 if structure else 0.5
    sigmas = schedule(steps, stage)
    activation_mib = len(coords) * (80 if dtype == torch.bfloat16 else 160) / 1024
    if free_mib and 2100 + activation_mib > free_mib:
        raise RuntimeError(
            f"COARSE_LIMIT {len(coords):,} shape tokens are too large for {free_mib:,} MiB of free VRAM. "
            "Use a smaller base mesh resolution or free GPU memory."
        )
    # BF16 weights for one stage occupy at most 2.63 GiB. Leave a fixed
    # workspace plus 80 KiB per sparse token for activations and CUDA overhead.
    expand = dtype == torch.bfloat16 and free_mib > 3950 + activation_mib
    print("[Coarse] " + ("Expanding the active INT8 stage to BF16." if expand
                          else "Keeping the active stage in INT8."), flush=True)
    model = Flow(path, stage, coords, dtype, expand)
    if model.projected != (projection is not None):
        raise ValueError("The coarse model and image conditioning belong to different engines.")
    context = context.to(device=coords.device, dtype=dtype)
    if projection is not None:
        projection = projection.to(device=coords.device, dtype=dtype)
    empty = torch.zeros_like(context)
    generator = torch.Generator("cpu").manual_seed(seed)
    # The structure sampler retains 24 padded channels, including them in CFG std.
    x = torch.randn((32, len(coords)), generator=generator, device="cpu").T.contiguous().to(coords.device)
    for idx, (sigma, next_sigma) in enumerate(zip(sigmas, sigmas[1:])):
        def predict(cond, proj):
            velocity = model(x[:, :8] if structure else x, sigma.to(coords.device), cond, proj)
            if structure:
                velocity = F.pad(velocity, (0, 24))
            return x - sigma * velocity

        positive = predict(context, projection)
        if sigma > cutoff:
            negative = predict(empty, None)
            guided = negative + 7.5 * (positive - negative)
            ratio = positive.std() / guided.std().clamp_min(1e-8)
            denoised = multiplier * (guided * ratio) + (1 - multiplier) * guided
        else:
            denoised = positive
        x = x + ((x - denoised) / sigma) * (next_sigma - sigma)
        progress(idx + 1, steps)
    if not torch.isfinite(x).all():
        raise ValueError(f"Non-finite output in the {stage} flow.")
    return x[:, :8] if structure else x
