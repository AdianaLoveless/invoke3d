"""Read the local Klein and Qwen GGUFs one projection at a time.

This worker understands only the two supplied quantizations. Nothing is
converted on disk. Attention and text conditioning use separate GPU phases.
"""

import functools
import os
from pathlib import Path
import tempfile
import warnings

import gguf
import numpy as np
import torch
import torch.nn.functional as F


class Weights:
    def __init__(self, path):
        reader = gguf.GGUFReader(str(path))
        self.tensors = {t.name: t for t in reader.tensors}

    def get(self, name, rows=None, dtype=torch.bfloat16):
        tensor = self.tensors[name]
        data = tensor.data if rows is None else tensor.data[rows]
        # Read-only mmap backed by the source file. Copy to the GPU before
        # doing any arithmetic, retaining the CPU file mapping as-is.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable")
            packed = torch.from_numpy(data).to("cuda")
        kind = tensor.tensor_type.name
        if kind == "F32":
            return packed.to(dtype=dtype)
        width = int(tensor.shape[0])
        if kind == "BF16":
            return packed.view(torch.bfloat16).view(-1, width).to(dtype=dtype)
        if kind == "Q4_0":
            from ultra_q4 import unpack
            return unpack(packed).view(-1, width).to(dtype=dtype)
        if kind == "Q6_K":
            return unpack_q6(packed).view(-1, width).to(dtype=dtype)
        raise ValueError(f"Unsupported GGUF type {kind} on {name}")


def unpack_q6(data):
    """Unpack each 210-byte Q6_K block into its 256 original weight values."""
    blocks = data.reshape(-1, 210)
    lo = blocks[:, :128].reshape(-1, 2, 64)
    lo = torch.stack((lo & 15, lo >> 4), dim=2).view(-1, 16, 16)
    hi = blocks[:, 128:192].reshape(-1, 2, 32)
    hi = torch.stack([((hi >> n) & 3) for n in (0, 2, 4, 6)], dim=2).view(-1, 16, 16)
    scales = blocks[:, 192:208].view(torch.int8).float()
    scale = blocks[:, 208:].view(torch.float16).float()
    return (lo | (hi << 4)).float().sub_(32).mul_((scales * scale).unsqueeze(-1))


# FLUX.2 Klein uses a fixed chat template around the empty prompt in both
# branches. These are Qwen3 token IDs for that exact string, then right padding.
_BLANK = [151644, 872, 198, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271]
_PAD = 151643


def _encode_qwen(path):
    w = Weights(path)
    n = len(_BLANK)
    embedding = w.get("token_embd.weight", _BLANK + [_PAD], torch.float32)
    x = torch.cat((embedding[:n], embedding[-1:].expand(512 - n, -1)))
    position = torch.arange(512, device="cuda", dtype=torch.float32)
    freq = 1_000_000.0 ** (-position[:64] / 64)
    angle = position[:, None, None] * freq
    cos, sin = angle.cos(), angle.sin()
    causal = position[None, :n] <= position[:, None]
    states = []

    def norm(tensor, key):
        return F.rms_norm(tensor, (tensor.size(-1),), w.get(prefix + key + ".weight", dtype=torch.float32), 1e-6)

    def linear(tensor, key):
        return F.linear(tensor, w.get(prefix + key + ".weight", dtype=torch.float32))

    def rotated(tensor):
        a, b = tensor.chunk(2, dim=-1)
        c, s = cos[:len(tensor)], sin[:len(tensor)]
        return torch.cat((a * c - b * s, b * c + a * s), dim=-1)

    for layer in range(27):
        prefix = f"blk.{layer}."
        h = norm(x, "attn_norm")
        # Padded positions still produce query embeddings for Klein. They are
        # never visible as keys/values, so only the 12 real tokens are needed.
        q = rotated(norm(linear(h, "attn_q").reshape(512, 32, 128), "attn_q_norm"))
        k = rotated(norm(linear(h[:n], "attn_k").reshape(n, 8, 128), "attn_k_norm"))
        v = linear(h[:n], "attn_v").reshape(n, 8, 128)
        attn = F.scaled_dot_product_attention(
            q.transpose(0, 1), k.transpose(0, 1).repeat_interleave(4, dim=0),
            v.transpose(0, 1).repeat_interleave(4, dim=0), attn_mask=causal,
        )
        x += linear(attn.transpose(0, 1).reshape(512, 4096), "attn_output")
        h = norm(x, "ffn_norm")
        hidden = F.silu(linear(h, "ffn_gate"), inplace=True).mul_(linear(h, "ffn_up"))
        x += linear(hidden, "ffn_down")
        if layer + 1 in (9, 18, 27):
            states.append(x.clone())
            print(f"UltraTex Qwen conditioning {layer + 1}/27", flush=True)
    result = torch.cat(states, dim=-1).unsqueeze(0).cpu()
    if not torch.isfinite(result).all():
        raise ValueError("Qwen3 returned invalid text embeddings")
    return result


@functools.lru_cache(maxsize=1)
def _cached_text(path, stat_key, directory):
    dst = None
    if directory:
        dst = Path(directory) / f"ultratex-qwen3-blank-v1-{stat_key}.npy"
        if dst.is_file():
            try:
                arr = np.load(dst, allow_pickle=False)
                if arr.shape == (1, 512, 12288) and arr.dtype == np.float32 and np.isfinite(arr).all():
                    print("UltraTex reused local blank prompt", flush=True)
                    return torch.from_numpy(arr)
            except (OSError, EOFError, ValueError):
                pass
    result = _encode_qwen(path)
    if dst:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as f:
            tmp = Path(f.name)
            np.save(f, result.numpy(), allow_pickle=False)
        try:
            os.replace(tmp, dst)
        finally:
            tmp.unlink(missing_ok=True)
    return result


def blank_text(path, cache_dir):
    st = path.stat()
    return _cached_text(str(path), f"{st.st_size:x}-{st.st_mtime_ns:x}", str(cache_dir) if cache_dir else None)
