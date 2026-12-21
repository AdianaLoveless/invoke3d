"""Direct3D-V3 1.1 single-view refinement in the model's private Python process.

Run with the Direct3D pack's .runtime/Scripts/python.exe -I -B -u and
--config job.json. The pack provides Mostafa Awad's standalone MIT worker,
its CUDA extensions, and DreamTech's Direct3D pipeline. Only those components
are loaded. No node registry, running server or Invoke Python imports.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image


PACK = "ComfyUI-Direct3D-V3-1.1-comfyui_nodes"
SIZES = (512, 1024, 1536)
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


def _model_index(root: Path, stages: list[int], work: Path) -> tuple[str, str]:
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
    # VecShape, the standalone worker and glTF all use Y-up. Keep coordinates,
    # triangle winding and the vertex order identical, including tiny pieces.
    trimesh.Trimesh(vertices=vertices, faces=faces, process=False).export(
        str(target), include_normals=False
    )


def _prepare(job: dict, root: Path, work: Path) -> dict:
    resolution = int(job.get("resolution", 1536))
    steps = int(job.get("steps", 8))
    guidance = float(job.get("guidance", 4.0))
    seed = int(job.get("seed", 2026))
    budget = int(job.get("max_tokens", 0))
    mode = job.get("gpu_memory", "6 GB")
    if resolution not in SIZES or mode not in ("6 GB", "8 GB"):
        raise ValueError("Expected resolution 512, 1024 or 1536 and gpu_memory '6 GB' or '8 GB'")
    if not 1 <= steps <= 50 or not 1 <= guidance <= 10:
        raise ValueError("Direct3D needs 1–50 steps and guidance between 1 and 10")
    if not 0 <= budget <= 300_000 or not 0 <= seed < 2**63:
        raise ValueError("Direct3D token budget or seed is outside the supported range")
    image = Path(job["image"]).resolve(strict=True)
    with Image.open(image) as im:
        if im.mode != "RGBA" or im.getextrema()[3] in ((0, 0), (255, 255)):
            raise ValueError("Direct3D needs an RGBA cutout with visible foreground and transparency")

    # These settings apply only to this worker. Set them before importing torch.
    for key in LOW_MEMORY:
        os.environ.pop(key, None)
    if mode == "6 GB":
        os.environ.update(LOW_MEMORY)
    os.environ.pop("DIRECT3D_V3_DEBUG_DIR", None)
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        PYTORCH_CUDA_ALLOC_CONF="backend:native", PYTORCH_ALLOC_CONF="backend:native",
    )
    stages = [r for r in SIZES if r <= resolution]
    model, encoder = _model_index(root, stages, work)
    coarse = work / "coarse.glb"
    _write_coarse(Path(job["mesh"]), coarse)
    return {
        "image": str(image), "use_alpha": True, "coarse_mesh": str(coarse),
        "model": model, "image_encoder": encoder, "offline": True, "dtype": "fp16",
        "raw_output": str(work / "surface"), "output": "",
        "resolution": resolution, "start_resolution": "512", "stage_mode": "cascade",
        "stages": stages, "steps": steps, "stage_steps": {str(r): steps for r in stages},
        "seed": seed, "guidance": guidance, "guidance_mode": "fdg",
        "fdg_high_scale": 5.5, "cfg_rescale": 0.0,
        "max_tokens": budget or (80_000 if mode == "6 GB" else 150_000),
        "token_fit": "shrink_to_fit", "accel_mode": "fast", "attention_backend": "efficient",
        "surface_extraction": "dual_contouring" if job.get("sharp_edges", False) else "marching_cubes",
        # PixelArtistry's low-VRAM graph performs cleanup separately.
        "sdf_smooth": 0, "taubin_iters": 0,
    }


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
        print(f"INFO Direct3D {config['stages']} / {job.get('gpu_memory', '6 GB')} / "
              f"{config['max_tokens']:,} tokens", flush=True)
        _run_installed(root, config)
        _publish(work, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    run(_read(args.config))
