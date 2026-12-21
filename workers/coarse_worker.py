# SPDX-License-Identifier: GPL-3.0-only
"""Offline TRELLIS.2 and four-view Pixal3D base mesh worker for 3D Studio.

Reads one local JSON job and emits a Y-up, front +Z triangle mesh for Direct3D.
Only the image views and checkpoint files are loaded from the configured assets.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time


PROFILES = ("Low VRAM", "Balanced", "Full Quality", "Maximum Detail")


def _path(value, key):
    if not isinstance(value, (str, Path)) or not Path(value).is_absolute():
        raise ValueError(f"{key} must be an absolute path.")
    return Path(value).resolve()


def read_options(config):
    job = dict(config)
    if job.get("engine") not in ("trellis2", "pixal3d"):
        raise ValueError("Choose trellis2 or pixal3d as the base mesh engine.")
    pixal = job["engine"] == "pixal3d"
    if job.setdefault("profile", "Low VRAM") not in PROFILES:
        raise ValueError("Provide a resolved GPU memory profile.")
    resolution = job.setdefault("resolution", 1536 if pixal else 1024)
    if type(resolution) is not int or resolution not in (512, 1024, 1536):
        raise ValueError("Base mesh resolution must be 512, 1024 or 1536.")
    for key, default, lo, hi in (
        ("seed", 42, 0, 2**64 - 1),
        ("structure_seed", 56, 0, 2**64 - 1),
        ("structure_steps", 30 if pixal else 20, 1, 100),
        ("shape_steps", 20 if pixal else 15, 1, 100),
        ("upsample_steps", 12 if pixal else 15, 1, 100),
        ("free_mib", 0, 0, 2**24),
    ):
        value = job.setdefault(key, default)
        if type(value) is not int or not lo <= value <= hi:
            raise ValueError(f"{key} must be an integer between {lo} and {hi}.")
    fov = job.setdefault("fov", 20.0)
    if type(fov) not in (int, float) or not 1 <= fov <= 90:
        raise ValueError("Pixal3D field of view must be between 1 and 90 degrees.")
    for key in ("comfy_root", "image", "out"):
        job[key] = _path(job.get(key), key)
    if job["out"].suffix.lower() != ".npz":
        raise ValueError("Expected an .npz base mesh output path.")
    if pixal:
        views = job.get("views")
        if not isinstance(views, list) or len(views) != 4:
            raise ValueError("Pixal3D needs four cutouts in front, left, back, right order.")
        job["views"] = [_path(path, "view") for path in views]
        if job["views"][0] != job["image"]:
            raise ValueError("The first Pixal3D view must be the front image.")
    else:
        job["views"] = [job["image"]]
    for view in job["views"]:
        if not view.is_file():
            raise FileNotFoundError(f"Missing base mesh image {view}")
    return job


def progress(value, message):
    print(f"COARSE_PROGRESS {value:.4f} {message}", flush=True)


def save_mesh(path, vertices, faces):
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as handle:
        temp = Path(handle.name)
    try:
        np.savez(temp, vertices=vertices.astype(np.float32, copy=False), faces=faces.astype(np.int32, copy=False))
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def run(config):
    job = read_options(config)
    root = job["comfy_root"]
    here = Path(__file__).resolve().parent
    # The portable Python ._pth includes the app folder. This worker only needs
    # direct model files and Torch, safetensors, NumPy and Pillow from Python.
    sys.path[:] = [str(here), str(here.parent)] + [p for p in sys.path if Path(p).resolve() != root]
    from assets import component_files, missing_files

    flow, vision, vae = component_files(root, job["engine"])
    missing = missing_files([flow, vision, vae])
    if missing:
        raise FileNotFoundError("Missing local 3D model files\n" + "\n".join(missing))
    pixal = job["engine"] == "pixal3d"
    title = "Pixal3D" if pixal else "TRELLIS.2"
    target = job["resolution"]
    progress(0, f"{title} preparing {target} base mesh")
    import torch
    import coarse_decode as decode
    import coarse_flow
    import coarse_vision
    import coarse_winding

    if not torch.cuda.is_available():
        raise RuntimeError(f"{title} requires CUDA. Check your GPU selection, NVIDIA driver and worker Python.")
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    available = int(torch.cuda.mem_get_info(device)[0] / 2**20)
    free = min(job["free_mib"] or available, available)
    lean = job["profile"] == "Low VRAM" or free < 6000
    budget = (48 if lean else 128 if free < 12000 else 256) * 2**20
    print(f"[{title}] {job['profile']}, {free:,} MiB available, {dtype}, "
          f"sparse gather limit {budget // 2**20} MiB", flush=True)

    def phase(name, fn, *args, **kwargs):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        result = fn(*args, **kwargs)
        torch.cuda.synchronize(device)
        print(f"[{title}] {name} took {time.perf_counter() - started:.1f}s, peak PyTorch allocation "
              f"{torch.cuda.max_memory_allocated(device)/2**30:.2f} GiB, reserved "
              f"{torch.cuda.max_memory_reserved(device)/2**30:.2f} GiB", flush=True)
        return result

    def report(label, start, end):
        return lambda i, n: progress(start + (end - start) * i / n, f"{title} {label} {i}/{n}")

    def decode_report(start, end):
        def update(level, count):
            progress(start + (end - start) * level / 4, f"{title} subdivision {level}/4, {count:,} points")
        return update

    def sample(stage, coords, grid, label, start, end, steps, seed):
        progress(start, f"{title} {label}, {len(coords):,} tokens")
        after_views = start + (end - start) * 0.1 if pixal else start
        context, projection = phase(label + " conditioning", coarse_vision.conditioning,
                                    tokens[1024 if grid > 32 else 512], images, vision, coords, grid,
                                    job["fov"], report("projecting views", start, after_views))
        return phase(label, coarse_flow.sample, flow, stage, coords, context, projection, dtype,
                     seed, steps, report(label, after_views, end), free)

    with torch.inference_mode():
        images = [coarse_vision.crop(path) for path in job["views"]]
        tokens = phase("DINOv3", coarse_vision.encode, images, vision, target > 512, device, dtype,
                       report("encoding images", 0.01, 0.10))
        line = torch.arange(16, dtype=torch.int32, device=device)
        lattice = torch.cartesian_prod(line, line, line)
        structure_end, shape_end = (0.39, 0.77) if target == 512 else (0.26, 0.46)
        structure = sample("structure_model", lattice, 16, "structure", 0.1, structure_end,
                           job["structure_steps"], job["structure_seed"])
        coords = phase("Structure decoder", decode.decode_structure, vae, structure, dtype)
        latent = sample("img2shape_512", coords, 32, "shape 512", structure_end + 0.01, shape_end,
                        job["shape_steps"], job["seed"])
        if target > 512:
            points = phase("Cascade coordinates", decode.decode_surface,
                           vae, coords, latent, dtype, budget, decode_report(0.46, 0.55),
                           coords_only=True, free_mib=free)
            coords = decode.quantize(points, target, pixal)
            del points, latent
            latent = sample("img2shape", coords, target // 16, f"shape {target}", 0.55, 0.80,
                            job["upsample_steps"], job["seed"])
        del tokens, images
        coords, field = phase("Shape decoder", decode.decode_surface,
                              vae, coords, latent, dtype, budget, decode_report(0.80, 0.96), free_mib=free)
        progress(0.97, f"{title} extracting triangles")
        vertices, faces = phase("Mesh extraction", decode.mesh, coords, field, target, pixal)
        del coords, latent, field
    torch.cuda.empty_cache()
    progress(0.98, f"{title} orienting the surface")
    coarse_winding.orient(vertices, faces)
    save_mesh(job["out"], vertices, faces)
    progress(1, f"{title} base mesh ready, {len(vertices):,} vertices and {len(faces):,} triangles")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    run(json.loads(parser.parse_args().config.read_text(encoding="utf-8-sig")))
