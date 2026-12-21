"""Unpack the streamed Q4_0 projection directly into bfloat16 on CUDA."""

import torch
import triton
import triton.language as tl


@triton.jit
def _q4(source, target, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    # A 32-value block has a half precision scale followed by 16 bytes
    # carrying the lower then upper halves of its quantized values.
    offset = (i // 32) * 18
    scale = tl.load(source.to(tl.pointer_type(tl.float16)) + offset // 2)
    byte = tl.load(source + offset + 2 + i % 16).to(tl.int32)
    nibble = (byte >> ((i // 16) % 2 * 4)) & 15
    tl.store(target + i, (nibble - 8).to(tl.float32) * scale.to(tl.float32))


def unpack(packed):
    n = packed.numel() // 18 * 32
    if not packed.is_contiguous() or n % 1024:
        raise ValueError("Expected a contiguous, whole-row Klein Q4_0 projection")
    target = torch.empty(n, dtype=torch.bfloat16, device=packed.device)
    _q4[(n // 1024,)](packed, target, 1024)
    return target
