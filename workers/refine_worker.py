"""Direct3D-V3 1.1 single- and four-view refinement in the model's private process.

Run with the Direct3D pack's .runtime/Scripts/python.exe -I -B -u and
--config job.json. The pack provides Mostafa Awad's standalone MIT worker,
its CUDA extensions, and DreamTech's Direct3D pipeline. The native LCM sampler
uses those same local weights. No node registry, server or Invoke Python imports.

JSON input: image (front) and optionally views = [front, left, back, right] or
{left: ..., back: ..., right: ...}. Each is a transparent RGBA PNG. Geometry
travels via mesh/out NPZ files in glTF coordinates, +Y up and +Z front.
weights="auto" prefers a complete original BF16 cascade on native 12 GB+
profiles. "w8g32" forces the pack's weights. "bf16" requires original files.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image


PACK = "ComfyUI-Direct3D-V3-1.1-comfyui_nodes"
SIZES = (512, 1024, 1536)
TOKEN_BUDGETS = {
    "6 GB": 80_000, "8 GB": 150_000, "12 GB": 200_000,
    "16 GB": 240_000, "24 GB": 300_000,
}
VIEWS = ("front", "left", "back", "right")
AZIMUTHS = {"left": 90, "back": 180, "right": 270}
LOW_MEMORY = {
    "STUDIO_VRAM_CAP_GB": "5.40",
    "DIRECT3D_V3_STREAM_BLOCKS": "1",
    "DIRECT3D_V3_TILE_CROSS_NORM": "1",
    "DIRECT3D_V3_REUSE_GELU": "1",
    "DIRECT3D_V3_SORT_QKV": "1",
    "DIRECT3D_V3_RELEASE_TOKENS": "20000",
}


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _stage_config(size: int) -> dict:
    """1.1 architecture for standalone checkpoints which have no JSON sidecar."""
    return {
        "resolution": size, "image_size": size, "mc_threshold": 0.1 if size == 512 else 0.0,
        "denoiser": {
            "in_channels": 1, "hidden_size": 1536, "context_dim": 5120,
            "depth": 22, "num_heads": 16, "patch_size": 8, "decoder_hidden_size": 4,
            "num_decoder_blocks": 2, "qk_norm": True, "qkv_bias": False,
            "window_size": size // 16, "shift_window": size // 32, "time_factor": 1000.0,
        },
    }


def _check_originals(root: Path, files: dict[str, str]):
    """Check the complete tensor layout on CPU, without allocating checkpoint weights."""
    sys.path[:0] = [str(root), str(root / "vendor" / "Direct3D-V3")]
    from flash_sdpa_compat import install
    install()
    import torch
    from direct3d.models.sparse_dit import SparseDiT
    from safetensors import safe_open, SafetensorError

    for size, path in files.items():
        with torch.device("meta"):
            expected = SparseDiT(**_stage_config(int(size))["denoiser"]).state_dict()
        try:
            with safe_open(path, framework="pt", device="cpu") as archive:
                keys = set(archive.keys())
                if keys != expected.keys():
                    missing = sorted(expected.keys() - keys)
                    extra = sorted(keys - expected.keys())
                    raise ValueError(f"Expected {len(expected)} tensors, missing {missing[:2]}, extra {extra[:2]}")
                for name, tensor in expected.items():
                    info = archive.get_slice(name)
                    dtype = info.get_dtype()
                    if tuple(info.get_shape()) != tuple(tensor.shape):
                        raise ValueError(f"Unexpected shape for {name}: {info.get_shape()}")
                    # Float32 norm vectors and biases are fine. All matrix
                    # weights must be unquantized BF16, including the decoder.
                    if dtype != "BF16" and not (tensor.ndim <= 1 and dtype == "F32"):
                        raise ValueError(f"Unexpected dtype for {name}: {dtype}")
        except (SafetensorError, OSError, ValueError) as exc:
            raise ValueError(f"Invalid Direct3D-V3 1.1 BF16 checkpoint {path}. {exc}") from exc


def _originals(root: Path, stages: list[int], mode: str, sampler: str, weights: str) -> dict[str, str]:
    if weights not in ("auto", "w8g32", "bf16"):
        raise ValueError("Direct3D weights must be auto, w8g32 or bf16")
    if weights == "w8g32":
        return {}
    if sampler != "native":
        if weights == "bf16":
            raise ValueError("Original BF16 weights require the native LCM sampler")
        return {}
    if weights == "auto" and mode in ("6 GB", "8 GB"):
        return {}
    folder = root.parent.parent / "models" / "diffusion_models"
    files = {str(size): str(folder / f"direct3d_v3_1.1_{size}_bf16.safetensors") for size in stages}
    missing = [p for p in files.values() if not Path(p).is_file()]
    if missing:
        if weights == "bf16":
            raise FileNotFoundError("Missing Direct3D-V3 1.1 BF16 checkpoint(s): " + ", ".join(missing))
        return {}
    try:
        _check_originals(root, files)
    except ValueError as exc:
        if weights == "bf16":
            raise
        print(f"WARNING {exc} Falling back to the complete W8G32 cascade.", flush=True)
        return {}
    return files


def _model_index(root: Path, stages: list[int], work: Path, *, original=False) -> tuple[str, str]:
    """Build a temporary index of local files. Never modify the shared weights."""
    shared = root.parent.parent / "models"
    config = _read(root / "models.json") if (root / "models.json").is_file() else {}
    roots = [shared / "Direct3D-V3-1.1", root / "models" / "Direct3D-V3-1.1"]
    if config.get("model_dir"):
        roots.insert(0, root / Path(config["model_dir"]).expanduser())
    encoders = [p / "image_encoder" for p in roots]
    encoders.extend([
        shared / "Direct3D-V3" / "image_encoder",
        root.parent / "ComfyUI-Direct3D-V3" / "models" / "Direct3D-V3" / "image_encoder",
    ])
    if config.get("image_encoder"):
        encoders.insert(0, root / Path(config["image_encoder"]).expanduser())

    def find(paths, label):
        for path in paths:
            if (path / "model.safetensors").is_file() and (path / "config.json").is_file():
                return path.resolve()
        raise FileNotFoundError(
            f"Missing {label} model.safetensors or config.json. Checked " + ", ".join(map(str, paths))
        )

    index = {}
    for size in stages:
        key = f"shape_transformers_{size}"
        if original:
            # The native loader takes explicit paths to the original files.
            # Create only small stage descriptors in this job's scratch area.
            folder = work / key
            folder.mkdir(exist_ok=True)
            (folder / "config.json").write_text(json.dumps(_stage_config(size)), encoding="utf-8")
        else:
            folder = find([p / n for p in roots for n in (key, f"{size}_1.1", str(size))], key)
            cfg = _read(folder / "config.json")
            if cfg.get("resolution") != size or cfg.get("denoiser", {}).get("depth") != 22:
                raise ValueError(f"Expected Direct3D-V3 1.1 ({size}, 22 blocks) in {folder}")
        index[key] = str(folder)
    encoder = find(encoders, "DINOv3")
    (work / "model_index.json").write_text(json.dumps(index), encoding="utf-8")
    (work / "config.json").write_text('{"model_index":"model_index.json"}', encoding="utf-8")
    return str(work), str(encoder)


def _validate(vertices, faces):
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3
            or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)):
        raise ValueError("Expected nonempty Nx3 vertices and Mx3 triangle indices")
    if vertices.dtype != np.float32 or faces.dtype != np.int32:
        raise ValueError("Expected float32 vertices and int32 faces")
    if not np.isfinite(vertices).all() or not np.any(np.ptp(vertices, axis=0) > 0):
        raise ValueError("Mesh has non-finite vertices or zero extent")
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("Mesh has out-of-range triangle indices")


def _write_coarse(source: Path, target: Path):
    import trimesh

    with np.load(source, allow_pickle=False) as mesh:
        vertices, faces = mesh["vertices"], mesh["faces"]
    _validate(vertices, faces)
    # All base workers hand off Y-up meshes. Keep coordinates,
    # triangle winding and the vertex order identical, including tiny pieces.
    trimesh.Trimesh(vertices=vertices, faces=faces, process=False).export(
        str(target), include_normals=False
    )


def _cutouts(job: dict) -> dict[str, str]:
    views = job.get("views")
    if views is None or views == [] or views == {}:
        inputs = {"front": job.get("image")}
    elif isinstance(views, (list, tuple)) and len(views) == 4:
        inputs = dict(zip(VIEWS, views))
    elif isinstance(views, dict) and set(views) in (set(VIEWS), set(VIEWS[1:])):
        inputs = {"front": job.get("image"), **views}
    else:
        raise ValueError("Four-view refinement needs front, left, back and right in that order")
    paths = {}
    for side, filename in inputs.items():
        if not filename:
            raise ValueError(f"Missing the {side} image")
        image = Path(filename).resolve(strict=True)
        with Image.open(image) as im:
            if im.mode != "RGBA" or im.getextrema()[3] in ((0, 0), (255, 255)):
                raise ValueError(f"The {side} image must be an RGBA cutout with foreground and transparency")
        paths[side] = str(image)
    return paths


def _memory(mode: str, cap: float) -> str:
    if mode not in (*TOKEN_BUDGETS, "auto"):
        raise ValueError(f"Unknown Direct3D GPU memory profile {mode!r}")
    if not math.isfinite(cap) or cap < 0:
        raise ValueError("vram_cap_gb must be zero (profile default) or a positive GiB value")

    # These settings apply only to this worker. Set them before importing torch.
    for key in LOW_MEMORY:
        os.environ.pop(key, None)
    os.environ.pop("DIRECT3D_V3_DEBUG_DIR", None)
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        PYTORCH_CUDA_ALLOC_CONF="backend:native", PYTORCH_ALLOC_CONF="backend:native",
    )
    if mode == "auto":
        import torch
        total = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 6
        mode = "6 GB"
        for profile in TOKEN_BUDGETS:
            if total >= int(profile.split()[0]) - 0.5:
                mode = profile
    if mode == "6 GB" or 0 < cap <= 6:
        os.environ.update(LOW_MEMORY)
    if cap:
        os.environ["STUDIO_VRAM_CAP_GB"] = str(cap)
    return mode


def _per_stage(job: dict, key: str, stages: list[int], default, cast, lo, hi) -> dict:
    settings = job.get(key) or {}
    if not isinstance(settings, dict) or any(str(k) not in ("512", "1024", "1536") for k in settings):
        raise ValueError(f"{key} must map stage resolutions to values")
    result = {}
    for stage in stages:
        value = cast(settings.get(str(stage), settings.get(stage, default)))
        if not lo <= value <= hi:
            raise ValueError(f"{key} at {stage} must be between {lo} and {hi}")
        result[str(stage)] = value
    return result


def _prepare(job: dict, root: Path, work: Path) -> dict:
    sampler = job.get("sampler", "worker")
    if sampler not in ("worker", "native"):
        raise ValueError("Direct3D sampler must be 'worker' or 'native'")
    native = sampler == "native"
    resolution = int(job.get("resolution", 1536))
    start = int(job.get("start_resolution", 512))
    if resolution not in SIZES or start not in SIZES or start > resolution:
        raise ValueError("Expected ascending Direct3D stage resolutions from 512, 1024 or 1536")
    stages = [r for r in SIZES if start <= r <= resolution]
    steps = int(job.get("steps", 15 if native else 8))
    guidance = float(job.get("guidance", 4.0))
    seed = int(job.get("seed", 2026))
    budget = int(job.get("max_tokens", 0))
    if not 1 <= steps <= 50 or not 1 <= guidance <= 10:
        raise ValueError("Direct3D needs 1–50 steps and guidance between 1 and 10")
    if not 0 <= budget <= 300_000 or not 0 <= seed < 2**63:
        raise ValueError("Direct3D token budget or seed is outside the supported range")
    stage_steps = _per_stage(job, "stage_steps", stages, steps, int, 1, 50)
    stage_guidance = _per_stage(job, "stage_guidance", stages, guidance, float, 1, 10)
    guidance_mode = job.get("guidance_mode", "cfg" if native else "fdg")
    detail, rescale = float(job.get("fdg_high_scale", 5.5)), float(job.get("cfg_rescale", 0))
    if guidance_mode not in ("cfg", "fdg", "apg") or not 0 <= detail <= 20 or not 0 <= rescale <= 1:
        raise ValueError("Expected cfg, fdg or apg guidance, 0–20 detail scale and 0–1 CFG rescale")
    if native and (guidance_mode != "cfg" or rescale):
        raise ValueError("Native LCM uses CFG without rescaling. Select worker for FDG, APG or rescaling.")
    mode = _memory(job.get("gpu_memory", "6 GB"), float(job.get("vram_cap_gb") or 0))
    speed = job.get("speed", "lossless" if native or mode not in ("6 GB", "8 GB") else "fast")
    view_speed = job.get("multiview_speed", "quality")
    if speed not in ("fast", "lossless", "off") or view_speed not in ("quality", "fast"):
        raise ValueError("Expected fast, lossless or off speed and quality or fast multiview_speed")
    originals = _originals(root, stages, mode, sampler, job.get("weights", "auto"))
    inputs = _cutouts(job)
    if (native or len(inputs) > 1) and not (root / "multiview.py").is_file():
        raise FileNotFoundError(f"Missing Direct3D-V3 1.1 multiview.py in {root}")
    model, encoder = _model_index(root, stages, work, original=bool(originals))
    coarse = work / "coarse.glb"
    _write_coarse(Path(job["mesh"]), coarse)
    config = {
        "image": inputs["front"], "use_alpha": True, "coarse_mesh": str(coarse),
        "model": model, "image_encoder": encoder, "offline": True, "dtype": "fp16",
        "weights": "bf16" if originals else "w8g32", "weight_files": originals,
        "raw_output": str(work / "surface"), "output": "",
        "resolution": resolution, "start_resolution": str(start), "stage_mode": "cascade",
        "stages": stages, "steps": steps, "stage_steps": stage_steps, "stage_guidance": stage_guidance,
        "seed": seed, "guidance": guidance, "guidance_mode": guidance_mode,
        "fdg_high_scale": detail, "cfg_rescale": rescale,
        "sampler": sampler, "gpu_memory": mode, "max_tokens": budget or TOKEN_BUDGETS[mode],
        "token_fit": "shrink_to_fit" if job.get("fit_large_meshes", True) else "preserve_scale",
        "accel_mode": speed, "attention_backend": "cudnn_fp16" if speed == "off" else "efficient",
        "surface_extraction": "dual_contouring" if job.get("sharp_edges", False)
                              else ("surface_nets" if native else "marching_cubes"),
        # PixelArtistry's low-VRAM graph performs cleanup separately.
        "sdf_smooth": 0, "taubin_iters": 0,
    }
    if len(inputs) > 1:
        # Match the respective sampler's view order when summing predictions.
        order = VIEWS[1:] if native else ("back", "left", "right")
        config["views"] = [
            dict(name=side, image=inputs[side], azimuth=AZIMUTHS[side], elevation=0,
                 weight=1.0, alpha=True) for side in order
        ]
        config.update(multiview_mode="facing", front_weight=1.0, multiview_feather=1,
                      multiview_share_uncond=view_speed == "fast", multiview_min_share=0.0)
    return config


def _run_installed(root: Path, config: dict):
    # Load the installed standalone runner by absolute filename, bypassing
    # the pack's __init__.py. Keep one process so cancellation stops inference.
    path = root / "worker.py"
    spec = importlib.util.spec_from_file_location("invoke3d_direct3d11", path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)

    def emit(*parts):
        # Discard the runner's internal handoff message. Only report RESULT
        # once this adapter has validated and published the actual NPZ file.
        if not (parts and str(parts[0]).startswith("RESULT ")):
            print(*parts, flush=True)

    worker.emit = emit
    if config["sampler"] == "native":
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from refine_native import run_native
        run_native(worker, config)
    else:
        worker._run(config)


def _publish(work: Path, out: Path):
    vertices = np.load(work / "surface.v.npy", mmap_mode="r", allow_pickle=False)
    faces = np.load(work / "surface.f.npy", mmap_mode="r", allow_pickle=False)
    _validate(vertices, faces)
    tmp = work / "validated.npz"
    np.savez(tmp, vertices=vertices, faces=faces)
    tmp.replace(out)
    print(f"RESULT {out} ({len(vertices):,} vertices, {len(faces):,} triangles)", flush=True)


def run(job: dict):
    root = Path(job["comfy_root"]).resolve() / "custom_nodes" / PACK
    if not (root / "worker.py").is_file():
        raise FileNotFoundError(f"Missing Direct3D-V3 1.1 standalone worker in {root}")
    out = Path(job["out"]).resolve()
    if out.suffix.lower() != ".npz" or out == Path(job["mesh"]).resolve():
        raise ValueError("The refinement output must be a separate .npz file")
    out.parent.mkdir(parents=True, exist_ok=True)
    print("INFO Preparing offline Direct3D-V3 1.1 refinement", flush=True)
    with tempfile.TemporaryDirectory(prefix="d3d-", dir=out.parent, ignore_cleanup_errors=True) as folder:
        work = Path(folder)
        config = _prepare(job, root, work)
        print("REFINE_INFO " + json.dumps(dict(weights=config["weights"], compute=config["dtype"],
                                               sampler=config["sampler"]), separators=(",", ":")), flush=True)
        print(f"INFO Direct3D {config['stages']} / {config['gpu_memory']} / "
              f"{config['max_tokens']:,} tokens / {len(config.get('views', [])) + 1} view(s) / "
              f"{config['sampler']} {config['guidance_mode'].upper()} / {config['accel_mode']}", flush=True)
        _run_installed(root, config)
        _publish(work, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    run(_read(args.config))
