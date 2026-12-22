"""Offline UltraTex albedo generation from a camera rig and one cutout.

Run inside the private Direct3D Python worker. Keep the graph runtime out of
sys.path. The bundled UltraTex core provides camera and token layout, the
denoising schedule and the sparse attention kernel.
"""

import gc
import importlib
import os
from pathlib import Path
import sys
import time


def check_weights(comfy_root):
    """Validate the local model paths without importing torch."""
    folder = Path(comfy_root) / "models"
    files = {
        "text": folder / "text_encoders/Qwen3-8B-Q6_K.gguf",
        "backbone": folder / "diffusion_models/flux-2-klein-base-9b-Q4_0.gguf",
        "adapter": folder / "loras/ultratex_flux2.safetensors",
        "vae": folder / "vae/flux2-vae.safetensors",
        "foreground": folder / "ultratex/ultratex_flux2_decoder.pt",
    }
    missing = [str(path) for path in files.values() if not path.is_file() or not path.stat().st_size]
    if missing:
        raise FileNotFoundError("Missing local UltraTex files. Select Reference texture or restore " +
                                ", ".join(missing))
    return files


def _release(torch, label):
    torch.cuda.synchronize()
    print(f"UltraTex {label} peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB allocated, "
          f"{torch.cuda.max_memory_reserved() / 2**20:.0f} MiB reserved", flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def _sample(files, core, attention, pack, text, seed, steps, denoise, cache_mib):
    import torch
    from ultra_flux import Klein

    model = Klein(files["backbone"], files["adapter"], attention, cache_mib=cache_mib)
    times = core("sampling").schedule(steps, pack.conditions.gbuffer.plan.sample_size,
                                      denoise, pack.init_tokens is not None)
    tensor = core("runtime").tensor_from
    ids = tensor(pack.position_ids).to("cuda")
    ref = tensor(pack.references).to("cuda", dtype=torch.bfloat16)
    text = text.to("cuda", dtype=torch.bfloat16)
    indices = tensor(pack.foreground_indices).long()
    rng = torch.Generator("cpu").manual_seed(seed)
    noise = torch.randn((1, pack.grid_h * pack.grid_w, 128), generator=rng)[:, indices].to("cuda")
    init = tensor(pack.init_tokens).to("cuda") if pack.init_tokens is not None else None
    keep = tensor(pack.keep_weights).to("cuda") if pack.keep_weights is not None else None
    x = noise if init is None else torch.lerp(init, noise, times[0])
    print(f"UltraTex Klein 9B, {len(model.pairs)} LoRA pairs, "
          f"{ids.size(1) + text.size(1):,} tokens, {len(times)-1} steps", flush=True)
    for i, (t, next_t) in enumerate(zip(times[:-1], times[1:]), 1):
        start = time.monotonic()
        # The supplied positive and negative prompts are identical. The
        # guidance branches collapse to a single prediction.
        pred = model.predict(torch.cat((x.to(ref.dtype), ref), dim=1), text, ids, t, pack.target_count)
        x = x + (next_t - t) * pred
        if keep is not None:
            x = torch.lerp(x, torch.lerp(init, noise, next_t), keep)
        if not torch.isfinite(x).all():
            raise ValueError(f"Nonfinite UltraTex prediction at step {i}")
        print(f"ULTRATEX {i} {len(times)-1} {time.monotonic()-start:.1f}s "
              f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
    return x.cpu()


def _decode(core, decoder, pack, values, policy, guided):
    import numpy as np
    from PIL import Image
    import torch

    runtime, contract = core("runtime"), core("contracts")
    store = runtime.Store(policy)
    gb = pack.conditions.gbuffer
    size = gb.plan.sample_size
    side = size // 16
    canvas = runtime.tensor_from(pack.conditions.background).repeat(1, 1, 2, 3)
    canvas = canvas.permute(0, 2, 3, 1).reshape(1, -1, 128).contiguous()
    canvas[:, runtime.tensor_from(pack.foreground_indices).long()] = values
    canvas = canvas.reshape(1, side * 2, side * 3, 128).permute(0, 3, 1, 2)
    images, masks = [None] * 6, [None] * 6
    for r, row in enumerate(core("geometry").GRID_ORDER):
        for c, index in enumerate(row):
            mask = np.zeros((size, size), dtype=bool)
            if index in gb.plan.active_indices:
                src = Image.fromarray(np.uint8(gb.masks[index].read()) * 255)
                mask = np.asarray(src.resize((size, size), Image.Resampling.NEAREST)) > 0
            masks[index] = store.put(mask)
            rgb = np.full((size, size, 3), 255, np.uint8)
            if mask.any():
                tile = canvas[:, :, r * side:(r + 1) * side, c * side:(c + 1) * side]
                result = decoder.decode(tile)[0]
                if not torch.isfinite(result).all():
                    raise ValueError(f"Nonfinite pixels in texture view {index}")
                rgb[mask] = np.uint8(result.numpy()[mask] * 255 + .5)
            images[index] = store.put(rgb)
    identity = runtime.fingerprint("studio-albedo-v1", *images)
    views = contract.ViewSet(gb.plan, tuple(images), tuple(masks), "albedo", identity, gb, guided=guided)
    return contract.ViewCollection((views,))


def generate_views(comfy_root, gbuffer, reference, policy, *, seed=0, steps=4, init_images=None,
                   keep_masks=None, denoise=1.0, cache_dir=None, guided=False, limit_mib=5376, cache_mib=0):
    """Return an UltraTex ViewCollection with the active cameras of one six-tile rig."""
    files = check_weights(comfy_root)
    if type(steps) is not int or not 1 <= steps <= 100 or type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("UltraTex expects 1–100 steps and a nonnegative 63-bit integer seed")
    if not 0 < denoise <= 1 or (init_images is None and (keep_masks is not None or denoise < 1)):
        raise ValueError("A partial denoise or keep mask requires initial views")
    if gbuffer.plan.sample_size not in (512, 768, 1024):
        raise ValueError("Choose an UltraTex view size of 512, 768 or 1024")
    if (type(limit_mib) is not int or type(cache_mib) is not int or not 5376 <= limit_mib <= 17408
            or not 0 <= cache_mib <= limit_mib - 5376):
        raise ValueError("Invalid UltraTex memory or weight cache budget.")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    packages = Path(comfy_root).parent / "python_embeded/Lib/site-packages"
    if not (Path(comfy_root).parent / ".invoke3d-library").is_file() and str(packages) not in sys.path:
        sys.path.append(str(packages))
    import torch
    from ultra_vae import TextureVAE
    from ultra_weights import blank_text

    if not torch.cuda.is_available():
        raise RuntimeError("Neural textures require CUDA. Select Reference texture for a CPU-only bake.")
    device = torch.cuda.current_device()
    total = torch.cuda.get_device_properties(device).total_memory
    limit = limit_mib * 2**20
    print(f"UltraTex budget {limit_mib} MiB, weight cache {cache_mib} MiB", flush=True)
    torch.cuda.set_per_process_memory_fraction(min(limit / total, 1.0), device)
    torch.cuda.reset_peak_memory_stats()
    base = type(gbuffer).__module__.removesuffix(".contracts")

    def core(module):
        return importlib.import_module(f"{base}.{module}")

    sparse = importlib.import_module(base.removesuffix(".core") + ".vendor.sparse_attention")
    attention = sparse.SparseLinearAttention(head_dim=128, topk=.20, BLKQ=128, BLKK=64)
    with torch.inference_mode():
        print("UltraTex preparing blank prompt", flush=True)
        text = blank_text(files["text"], cache_dir)
        _release(torch, "Qwen")
        print("UltraTex encoding camera normals and reference", flush=True)
        encoder = TextureVAE(files["vae"])
        conditions, _ = core("conditions").encode_conditions(
            encoder, reference, gbuffer, policy, init_images=init_images, keep_masks=keep_masks
        )
        del encoder
        pack, _ = core("conditions").build_tokens(conditions, policy)
        _release(torch, "encoder")
        values = _sample(files, core, attention, pack, text, seed, steps, denoise, int(cache_mib))
        _release(torch, "Klein")
        print("UltraTex decoding texture views", flush=True)
        decoder = TextureVAE(files["vae"], files["foreground"])
        result = _decode(core, decoder, pack, values, policy, guided)
        del decoder
        _release(torch, "decoder")
        return result
