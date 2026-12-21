"""Single-batch, streamed FLUX.2 Klein base 9B forward pass for UltraTex.

Weights use the installed BFL naming scheme. The texture LoRA covers the
attention projections of the double-stream layers and both single-stream
projections. Split QKV from the single-block MLP to bound activation memory.
"""

import math

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from ultra_weights import Weights


_WIDTH = 4096
_HEADS = 32
_TILE = 2048
_DTYPE = torch.bfloat16


def _chunks(n):
    for start in range(0, n, _TILE):
        yield slice(start, min(start + _TILE, n))


def _rope(ids):
    # Four axes with 32 features each and interleaved real/imaginary pairs.
    omega = 2000.0 ** (-torch.arange(16, dtype=torch.float64, device=ids.device) / 16)
    phase = (ids[..., None].double() * omega).reshape(-1, 64)
    return torch.complex(phase.cos().float(), phase.sin().float()).unsqueeze(1)


def _rotate(x, weight, frequencies):
    norm = F.rms_norm(x.float(), (128,), weight, eps=torch.finfo(torch.float32).eps)
    pair = torch.view_as_complex(norm.reshape(*x.shape[:-1], 64, 2))
    return torch.view_as_real(pair * frequencies).flatten(-2).to(dtype=_DTYPE)


def _modulate(x, modulation):
    shift, scale = modulation[:2]
    return torch.addcmul(shift, F.layer_norm(x, (_WIDTH,), eps=1e-6), 1 + scale)


class Klein:
    def __init__(self, backbone, adapter, attention, cache_mib=0):
        # Keep only immutable final projections. No second LoRA application on reuse.
        self.cached = {}
        self.cache_bytes = int(cache_mib) * 2**20
        self.base = Weights(backbone)
        self.attention = attention
        self.pairs = {}
        state = load_file(adapter, device="cpu")
        expected = {f"single_blocks.{i}.linear{j}" for i in range(24) for j in (1, 2)}
        expected |= {f"double_blocks.{i}.{module}" for i in range(8)
                     for module in ("img_attn.proj", "img_attn.qkv", "txt_attn.proj", "txt_attn.qkv")}
        for key, a in state.items():
            if ".lora_A." not in key:
                continue
            name = key.removeprefix("base_model.model.").split(".lora_A.")[0]
            b = state.get(key.replace(".lora_A.", ".lora_B."))
            weight = self.base.tensors.get(name + ".weight")
            if (b is None or weight is None or a.shape[0] != b.shape[1] or
                    tuple(weight.shape) != (a.shape[1], b.shape[0])):
                raise ValueError(f"UltraTex LoRA does not match the Klein projection {name}")
            self.pairs[name] = a, b
        if set(self.pairs) != expected or len(state) != 2 * len(expected):
            raise ValueError("Use the released 80-pair UltraTex FLUX.2 albedo LoRA with Klein base 9B")

    def _weight(self, name, rows=None):
        key = (name, None if rows is None else (rows.start, rows.stop, rows.step))
        if key in self.cached:
            return self.cached[key]
        w = self.base.get(name + ".weight", rows)
        if name in self.pairs:
            a, b = self.pairs[name]
            # Released adapter: alpha == rank, strength 1. No permanent merge.
            if rows is not None:
                b = b[rows]
            w.addmm_(b.to("cuda", dtype=_DTYPE), a.to("cuda", dtype=_DTYPE))
        size = w.untyped_storage().nbytes()
        if size <= self.cache_bytes:
            self.cached[key] = w
            self.cache_bytes -= size
        return w

    def _linear(self, x, name):
        return F.linear(x, self._weight(name))

    def _project(self, x, modulation, target, freq, prefix, joint=False):
        if joint:
            # linear1 stores Q, K, V, gate and value in that order.
            w = self._weight(prefix + ".linear1", slice(0, 3 * _WIDTH))
        else:
            w = self._weight(prefix + ".qkv")
        qs, ks = [self.base.get(prefix + ".norm." + name + "_norm.scale", dtype=torch.float32)
                  for name in ("query", "key")]
        for rows in _chunks(len(x)):
            qkv = F.linear(_modulate(x[rows], modulation), w)
            q, k, v = qkv.view(-1, 3, _HEADS, 128).unbind(1)
            target[0, 0, :, rows, :] = _rotate(q, qs, freq[rows]).transpose(0, 1)
            target[1, 0, :, rows, :] = _rotate(k, ks, freq[rows]).transpose(0, 1)
            target[2, 0, :, rows, :] = v.transpose(0, 1)

    def _update(self, x, attn, mod, prefix, joint=False):
        if joint:
            ffn = self._weight(prefix + ".linear1", slice(3 * _WIDTH, None))
            out = self._weight(prefix + ".linear2")
        else:
            proj = self._weight(prefix + "_attn.proj")
            for rows in _chunks(len(x)):
                x[rows].addcmul_(F.linear(attn[rows], proj), mod[2])
            del proj
            mod = mod[3:]
            ffn = self._weight(prefix + "_mlp.0")
            out = self._weight(prefix + "_mlp.2")
        for rows in _chunks(len(x)):
            gate, value = F.linear(_modulate(x[rows], mod), ffn).chunk(2, dim=-1)
            mlp = F.silu(gate).mul_(value)
            if joint:
                mlp = torch.cat((attn[rows], mlp), dim=-1)
            x[rows].addcmul_(F.linear(mlp, out), mod[2])
            del mlp, gate, value

    def _attend(self, qkv):
        attn = self.attention(*qkv.unbind(0))
        return attn[0].transpose(0, 1).reshape(-1, _WIDTH)

    def _time(self, timestep):
        t = torch.tensor(timestep, device="cuda", dtype=_DTYPE).mul(1000).float()
        phase = t * torch.exp(-math.log(10_000.0) * torch.arange(128, device="cuda") / 128)
        vector = self._linear(torch.cat((phase.cos(), phase.sin())).to(_DTYPE)[None], "time_in.in_layer")
        return F.silu(self._linear(F.silu(vector), "time_in.out_layer"))

    def predict(self, image, text, positions, timestep, count):
        vec = self._time(timestep)
        im = self._linear(image[0].to(_DTYPE), "img_in")
        tx = self._linear(text[0].to(_DTYPE), "txt_in")
        mod_i = self._linear(vec, "double_stream_modulation_img.lin").chunk(6, dim=-1)
        mod_t = self._linear(vec, "double_stream_modulation_txt.lin").chunk(6, dim=-1)
        text_ids = torch.zeros((len(tx), 4), device="cuda")
        text_ids[:, 3] = torch.arange(len(tx), device="cuda")
        freq = _rope(torch.cat((text_ids, positions[0]), dim=0))
        n = len(tx)
        # Reuse one contiguous head-major attention buffer at every layer.
        qkv = im.new_empty((3, 1, _HEADS, n + len(im), 128))
        for layer in range(8):
            p = f"double_blocks.{layer}."
            self._project(tx, mod_t, qkv[:, :, :, :n], freq[:n], p + "txt_attn")
            self._project(im, mod_i, qkv[:, :, :, n:], freq[n:], p + "img_attn")
            attn = self._attend(qkv)
            self._update(tx, attn[:n], mod_t, p + "txt")
            self._update(im, attn[n:], mod_i, p + "img")
            del attn
        x = torch.cat((tx, im), dim=0)
        del tx, im
        mod = self._linear(vec, "single_stream_modulation.lin").chunk(3, dim=-1)
        for layer in range(24):
            p = f"single_blocks.{layer}"
            self._project(x, mod, qkv, freq, p, joint=True)
            attn = self._attend(qkv)
            self._update(x, attn, mod, p, joint=True)
            del attn
        del qkv
        mod = self._linear(vec, "final_layer.adaLN_modulation.1").chunk(2, dim=-1)
        return self._linear(_modulate(x[n:n + count], mod), "final_layer.linear")[None].float()
