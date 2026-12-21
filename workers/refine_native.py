"""Independent Direct3D 1.1 simple-schedule LCM cascade.

Runs only in the isolated Direct3D process. Uses the pack's sparse voxelizer,
image encoder, denoiser and lossless quarter turns. PixelArtistry 01/05 use
denoise=1 and restart the same seed at each resolution. Local checkpoints
can be the local W8G32 pack or the original unquantized BF16 files. The
accelerated network computes in FP16 with FP32 decoder residuals. Use
area-weighted mesh normals in place of the reference's SDF-derived normals.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


def simple_sigmas(steps: int) -> list[float]:
    """Sample the descending 1000-entry flow schedule at floor(i * 1000 / steps)."""
    stride = 1000.0 / steps
    return [float(np.float32((1000 - int(i * stride)) / 1000)) for i in range(steps)] + [0.0]


def view_weights(coords, normals, frames, grid):
    """Smooth the patch normals, then blend each camera's positive facing cosine^8."""
    table = normals.new_zeros((grid, grid, grid, 3))
    xyz = tuple(coords.long().T)
    table[xyz] = normals
    pooled = F.avg_pool3d(table.permute(3, 0, 1, 2)[None], 3, stride=1, padding=1)
    facing = F.normalize(pooled[0].permute(1, 2, 3, 0)[xyz], dim=1)
    cameras = torch.stack([frame.direction for frame in frames]).to(facing)
    weights = (facing @ cameras.T).clamp_min_(0).pow_(8)
    weights[:, 0] += 1e-4
    return weights / weights.sum(1, keepdim=True)


def _turned(x, frame, dtype):
    if frame.identity:
        return x.to(dtype)
    result = torch.empty_like(x, dtype=dtype)
    for src, dst in zip(x.split(8192), result.split(8192)):
        dst.copy_(src.index_select(1, frame.gather))
    return result


@torch.inference_mode()
def sample_lcm(model, coords, contexts, frames, weights, *, seed, steps, guidance,
               share_uncond=False, on_step=None):
    """Predict each view on its rotated voxels, blend in object space and re-noise.

    Channels precede patches in the native latent layout. Initial noise is drawn
    on CPU. The sampler's own independent generator runs on the inference device.
    Keep the denoiser's clamp on x0, without clamping the CFG extrapolation.
    """
    n = len(coords)
    width = model.patch_size**3 * model.out_channels
    device = coords.device
    init = torch.Generator(device="cpu").manual_seed(seed)
    rng = torch.Generator(device=device).manual_seed(seed + int(device.type == "cpu"))
    x = torch.randn((width, n), generator=init, dtype=torch.float32).T.contiguous().to(device)
    layout = [slice(0, n)]
    sigmas = simple_sigmas(steps)
    release = device.type == "cuda" and n > int(os.environ.get("DIRECT3D_V3_RELEASE_TOKENS", "80000"))
    for i, (sigma, next_sigma) in enumerate(zip(sigmas, sigmas[1:])):
        t = x.new_tensor([1.0 - sigma])
        scale = guidance if 0.1 <= sigma <= 0.9 else 1.0
        blend = torch.zeros_like(x)
        shared = None
        for j, (context, frame) in enumerate(zip(contexts, frames)):
            cond = context.to(device)
            local = _turned(x, frame, cond.dtype)
            pred = model(local, frame.coords, layout, t, cond)
            uncond = None
            if scale != 1.0 and shared is None:
                # The 1.1 value projection has no bias. An all-zero context
                # contributes only the output bias in each cross-attention.
                uncond = model(local, frame.coords, layout, t, cond, null_context=True)
                if share_uncond:
                    shared = uncond
            del cond, local
            for start in range(0, n, 8192):
                rows = slice(start, start + 8192)
                y = pred[rows].float()
                if not frame.identity:
                    y = y.index_select(1, frame.scatter)
                if scale != 1.0:
                    if shared is not None:
                        u = shared[rows].float()
                    else:
                        u = uncond[rows].float()
                        if not frame.identity:
                            u = u.index_select(1, frame.scatter)
                    y = u + scale * (y - u)
                    del u
                if weights is None:
                    blend[rows].copy_(y)
                else:
                    blend[rows].addcmul_(y, weights[rows, j:j + 1])
                del y
            del pred, uncond
            if release:
                torch.cuda.empty_cache()
        del shared, x
        if next_sigma > 0:
            noise = torch.randn((width, n), device=device, generator=rng, dtype=blend.dtype)
            blend.mul_(1.0 - next_sigma).add_(noise.T, alpha=next_sigma)
            del noise
        x = blend
        if on_step:
            on_step(i + 1, steps)
    return x


def _pixels(path):
    """Tight foreground on grey, BGR channel order, centered on a white square."""
    with Image.open(path) as image:
        alpha = image.getchannel(3)
        has_mask = np.count_nonzero(np.asarray(alpha)) >= image.width * image.height * .001
        pixels = image.crop(alpha.getbbox()) if has_mask else image
        rgba = torch.from_numpy(np.array(pixels, dtype=np.uint8)).float().div_(255)
        if not has_mask:
            rgba[:, :, 3].fill_(1)
    bgr = torch.lerp(rgba.new_tensor(127 / 255), rgba[:, :, :3], rgba[:, :, 3:]).flip(2)
    h, w = bgr.shape[:2]
    side = max(h, w)
    l, t = (side - w) // 2, (side - h) // 2
    square = F.pad(bgr.permute(2, 0, 1), (l, side - w - l, t, side - h - t), value=1)
    return F.interpolate(square[None], (1536, 1536), mode="bilinear", align_corners=False, antialias=True)


def _encode(config, dtype, device, emit):
    import accel
    from direct3d.models.image_encoder import DINOv3FeatureExtractor

    try:
        encoder = accel.load_dino(config["image_encoder"], dtype, device)
    except (KeyError, AttributeError, ImportError, TypeError) as exc:
        emit(f"INFO Falling back to local DINOv3 loader ({exc})")
        encoder = DINOv3FeatureExtractor(config["image_encoder"], dtype=dtype,
                                         local_files_only=True).to(device)
    result = {size: [] for size in config["stages"]}
    for view in [{"name": "front", "image": config["image"]}, *config.get("views", [])]:
        emit(f"INFO Encoding {view['name']} view with local DINOv3")
        pixels = _pixels(view["image"])
        for size in result:
            result[size].append(encoder(pixels, size).to(device="cpu", dtype=dtype))
    return result


def _trim():
    gc.collect()
    torch.cuda.empty_cache()
    if hasattr(torch._C, "_host_emptyCache"):
        torch._C._host_emptyCache()


def _stream_blocks(gib, tokens):
    """Stream weights when the remaining room is needed for voxel activations."""
    return (gib < 7 or (gib <= 9 and tokens > 70_000)
            or (gib <= 13 and tokens > 145_000) or (gib <= 17 and tokens > 215_000))


def _runtime(worker, config):
    # The private process owns these settings for its entire lifetime.
    for key in ("TRIM_BLOCK", "HOST_SKIPS", "STAGE_QKV", "TILE_FINAL_NORM", "UNMASK_SINGLE_WINDOWS"):
        os.environ["DIRECT3D_V3_" + key] = "1"
    os.environ["DIRECT3D_V3_VOXEL_BACKEND"] = "sparse"
    sys.path.insert(0, str(worker.UPSTREAM))
    from flash_sdpa_compat import install
    install(cudnn_fp16=config["attention_backend"] == "cudnn_fp16")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable to the Direct3D worker. Check the private runtime and NVIDIA driver.")
    worker._studio_vram_cap()
    device = torch.device("cuda", torch.cuda.current_device())
    props = torch.cuda.get_device_properties(device)
    gib = min(props.total_memory / 2**30, float(config["gpu_memory"].split()[0]),
              float(os.environ.get("STUDIO_VRAM_CAP_GB", "inf")))
    import accel
    dtype = torch.float16
    speed, reason = accel.check(config["accel_mode"], device, dtype)
    worker.emit(f"INFO Native LCM / simple, seed {config['seed']} per stage, CFG 0.1–0.9, "
                f"{props.name}, {gib:.2f} GiB profile, acceleration {speed} ({reason})")
    if speed != "off":
        accel.patch_runtime(speed)
    return device, dtype, speed, gib


def _denoiser(file, settings, device, dtype, speed, stream, emit):
    import accel
    from direct3d.models.checkpoint import load_denoiser
    from safetensors import safe_open

    with safe_open(file, framework="pt", device="cpu") as weights:
        fmt = (weights.metadata() or {}).get("format", "safetensors")
    emit(f"INFO Local weights {fmt}, {dtype} inference, block streaming {stream}")
    for flag in ("REUSE_GELU", "SORT_QKV", "TILE_CROSS_NORM"):
        os.environ["DIRECT3D_V3_" + flag] = "1" if stream else "0"
    model = load_denoiser(file, settings["denoiser"], dtype, device=device, stream_blocks=stream)
    if speed != "off":
        # Even with fast attention, avoid requantizing the geometry weights.
        accel.prepare_model(model, "lossless", device, stream=stream, log=emit)
    return model


@torch.inference_mode()
def run_native(worker, config):
    """Run only one encoder or geometry model at a time on the selected device."""
    device, dtype, speed, gib = _runtime(worker, config)
    import multiview
    from coarse_input import upload_coarse
    from direct3d.utils.voxelization import mesh_patches
    from refine_surface import surface_nets

    emit = worker.emit
    phase = worker._phase_logger(torch.cuda, device)
    index = json.loads((Path(config["model"]) / "model_index.json").read_text(encoding="utf-8"))
    views = config.get("views", [])
    angles = [0] + [spec["azimuth"] for spec in views]
    names = ["front"] + [spec["name"] for spec in views]
    with phase("encode_image"), torch.autocast("cuda", dtype=dtype):
        contexts = _encode(config, dtype, device, emit)
    _trim()
    with phase("load_coarse_and_upload"):
        vertices, faces = upload_coarse(config["coarse_mesh"], device)

    for size in config["stages"]:
        folder = Path(index[f"shape_transformers_{size}"])
        settings = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
        patch = int(settings["denoiser"]["patch_size"])
        grid = size // patch
        steps = config["stage_steps"][str(size)]
        guidance = config["stage_guidance"][str(size)]
        scale = 1.0

        def accepted(initial, used, retries, factor):
            nonlocal scale
            scale = factor
            emit(f"INFO Stage {size} voxelization: initial_tokens={initial}, accepted_tokens={used}, "
                 f"shrink_iterations={retries}, effective_mesh_scale={scale:.6f}")

        def progress(done, count):
            emit(f"PROGRESS {size} {done} {count}")
            if worker._studio_cancelled():
                raise SystemExit(3)

        emit(f"STAGE {size} voxelize coarse mesh")
        with phase("voxelization", size):
            low, high = vertices.amin(0), vertices.amax(0)
            center = (low + high) / 2
            coords = mesh_patches(vertices, faces, size, patch, config["max_tokens"],
                                  search_margin=0.0, on_accepted=accepted,
                                  allow_shrink=config["token_fit"] == "shrink_to_fit").int()
            # mesh_patches fits the longest axis to 95% of the grid, with
            # an optional additional scale to meet the user's token budget.
            restore_scale = (high - low).max() / (0.95 * scale)
            frames = [multiview.ViewFrame(coords, patch, grid, angle, 0) for angle in angles]
            weights = None
            if views:
                normals = multiview.patch_normals(vertices, faces, coords[:, 1:], size, patch, scale)
                weights = view_weights(coords[:, 1:], normals, frames, grid)
                del normals
                shares = weights.mean(0).tolist()
                emit(f"INFO Stage {size} multiview patch share: " + ", ".join(
                    f"{name} {share:.1%}" for name, share in zip(names, shares)))
            del vertices, faces
        _trim()
        emit(f"STAGE {size} load checkpoint")
        with phase("load_denoiser_stream_to_cuda", size):
            file = Path(config["weight_files"].get(str(size), folder / "model.safetensors"))
            model = _denoiser(file, settings, device, dtype, speed, _stream_blocks(gib, len(coords)), emit)
        _trim()
        emit(f"STAGE {size} sampling")
        with phase("sample", size), torch.autocast("cuda", dtype=dtype):
            sdf = sample_lcm(model, coords, contexts.pop(size), frames, weights, seed=config["seed"],
                             steps=steps, guidance=guidance, on_step=progress,
                             share_uncond=config.get("multiview_share_uncond", False))
        del model, frames, weights
        _trim()
        sharp = config["surface_extraction"] == "dual_contouring" and size == config["resolution"]
        emit(f"STAGE {size} " + ("dual contouring" if sharp else "surface nets"))
        with phase("dual_contouring" if sharp else "surface_nets", size):
            if sharp:
                from direct3d.utils.sparse_dc import sparse_dc_infer
                decode = sparse_dc_infer
            else:
                decode = surface_nets
            vertices, faces = decode(sdf, coords[:, 1:], size, patch, threshold=float(settings["mc_threshold"]))
            vertices.mul_(restore_scale).add_(center)
            del sdf, coords
        _trim()
        emit(f"INFO Stage {size} output: {len(vertices)} vertices, {len(faces)} triangles")
    with phase("raw_mesh_output", config["resolution"]):
        np.save(config["raw_output"] + ".v.npy", vertices.float().contiguous().cpu().numpy())
        np.save(config["raw_output"] + ".f.npy", faces.int().contiguous().cpu().numpy())
