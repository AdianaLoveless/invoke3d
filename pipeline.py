"""Local single- and four-view 3D jobs, with one isolated inference worker at a time."""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps
from .child_job import track
from .viewer import inspect_glb, write_viewer
from .studio_paths import read_settings, VERSION, AUTHOR, primary_python
from . import memory
from .assets import bf16_files, component_files, missing_files
from .views import CAMERAS, MODES, unpack

PACK = Path(__file__).resolve().parent
WORKERS = PACK / "workers"
REFINER = "ComfyUI-Direct3D-V3-1.1-comfyui_nodes"
PAINT = ("Off", "Reference", "UltraTex Draft", "UltraTex", "UltraTex Plus")
GPU_LOCK = threading.Lock()
STAGES = [512, 1024, 1536]
# Coarse percentage estimates, calibrated against the local 4060. Never use
# wall time for progress, as steps may take longer on high-detail inputs.
SHAPE_END = {0: .81, 512: .64, 1024: .45, 1536: .23}
STAGE_COST = {512: 1, 1024: 3, 1536: 9}


@dataclass(frozen=True)
class Options:
    resolution: int = 1024  # 0 exports the coarse mesh
    shape_seed: int = 42
    refine_seed: int = 2026
    shape_steps: int = 50
    refine_steps: int = 8
    target_faces: int = 2_000_000
    save_raw: bool = False
    cleanup: bool = True
    sharp_edges: bool = False
    background: str = "Auto"
    name: str = "Sculpt"
    texture: str = "Off"
    atlas: int = 2048
    texture_steps: int = 6
    texture_seed: int = 0
    color_match: int = 60
    viewer: bool = True
    source_mode: str = "VecShape"
    profile: str = "Auto"
    sampler: str = "worker"
    weights: str = "auto"
    watertight: bool = False
    coarse_resolution: int = 0  # automatic, independent of the last Direct3D grid


@dataclass(frozen=True)
class Runtime:
    root: Path
    dino: Path
    cache: Path
    qwen: Path | None = None

    @classmethod
    def local(cls):
        return cls(**read_settings())

    @property
    def refiner(self):
        return self.root / "custom_nodes" / REFINER

    def python(self, stage):
        if stage in ("refine", "neural", "diagonal"):
            return self.refiner / ".runtime/Scripts/python.exe"
        return primary_python(self.root)

    def check(self, opts, segment, *, reuse=False):
        if opts.resolution not in [0, *STAGES]:
            raise ValueError("Choose a supported refinement resolution")
        if opts.texture not in PAINT or opts.atlas not in (1024, 2048, 4096):
            raise ValueError("Choose an available paint method and texture size.")
        if not 1 <= opts.texture_steps <= 30 or not 0 <= opts.color_match <= 100:
            raise ValueError("Invalid UltraTex steps or color strength.")
        if opts.source_mode not in MODES or opts.profile not in memory.PROFILES:
            raise ValueError("Choose a supported source and GPU profile.")
        if opts.sampler not in ("worker", "native") or opts.coarse_resolution not in (0, *STAGES):
            raise ValueError("Choose an available refinement method and base mesh size.")
        if opts.weights not in ("auto", "w8g32", "bf16"):
            raise ValueError("Unknown Direct3D checkpoint precision.")
        files = []
        if not reuse:
            files += [WORKERS / "mesh_worker.py", WORKERS / "mesh_native.dll"]
            if opts.source_mode == "VecShape":
                files += [self.dino / "model.safetensors", self.dino / "config.json",
                          self.root / "custom_nodes/VecShape-ComfyUI-nodes/vecshape/__init__.py",
                          self.root / "models/VecShape_int8/dit/model.safetensors",
                          self.root / "models/VecShape_int8/vea/model.safetensors",
                          WORKERS / "vecshape_worker.py"]
            else:
                engine = "trellis2" if opts.source_mode == "TRELLIS.2" else "pixal3d"
                files += [WORKERS / name for name in ("coarse_worker.py", "coarse_flow.py", "coarse_decode.py",
                                                       "coarse_vision.py", "coarse_winding.py")]
                files += component_files(self.root, engine)
            if opts.watertight:
                files += [WORKERS / "watertight_worker.py", WORKERS / "watertight_audit.py",
                          *component_files(self.root, "wtivo")]
        if segment:
            files += [self.root / "models/background_removal/birefnet.safetensors",
                      WORKERS / "cutout_worker.py", WORKERS / "birefnet_standalone.py"]
        if opts.resolution and not reuse:
            files += [self.python("refine"), self.refiner / "worker.py", WORKERS / "refine_worker.py"]
            if opts.sampler == "native" or opts.source_mode.startswith("Pixal3D"):
                files += [self.refiner / "multiview.py"]
            if opts.sampler == "native":
                files += [WORKERS / "refine_native.py", WORKERS / "refine_surface.py"]
            if opts.weights == "bf16":
                if opts.sampler != "native":
                    raise ValueError("Select Staged sampling to use BF16 checkpoints, or set checkpoints to Auto.")
                files += bf16_files(self.root, opts.resolution)
            # Resolve any configured alternate model locations inside the refinement adapter.
        files += [self.python("mesh")]
        if opts.viewer:
            files += [WORKERS / "proxy_worker.py", WORKERS / "proxy_meshopt.dll",
                      *(PACK / "viewer" / filename for filename in ("index.html", "style.css", "app.js", "render.js"))]
        if opts.texture != "Off":
            files += [WORKERS/"texture_preview.py", WORKERS/"texture_native.dll", WORKERS/"texture_atlas.py"]
        if opts.texture == "Reference":
            files += [WORKERS/name for name in ("texture_worker.py","texture_camera.py","texture_material.py")]
        if opts.texture.startswith("UltraTex"):
            from .workers.ultra_neural import check_weights
            check_weights(self.root)
            files += [self.python("neural")]
            files += [WORKERS/name for name in ("neural_worker.py","bake_worker.py","studio_ultra.py",
                      "ultra_neural.py","ultra_vae.py","ultra_weights.py","ultra_flux.py","ultra_q4.py")]
            files += [self.root/"custom_nodes/comfyui_ultratex_modular"/name for name in
                      ("core/conditions.py","core/fastbake.py","vendor/sparse_attention/__init__.py")]
            if opts.texture == "UltraTex Plus":
                files += [WORKERS/"ultra_diagonal.py"]
        missing = missing_files(files)
        if missing:
            raise FileNotFoundError("3D Studio is missing local files. Run Install.cmd for the selected features "
                                    "or Configure.cmd for an existing portable library. "
                                    + " | ".join(missing))


def safe_name(label):
    cleaned = re.sub(r"[^\w-]+", "-", label.strip(), flags=re.UNICODE).strip("-_")[:48]
    if re.fullmatch(r"(?i)(con|aux|prn|nul|com[0-9¹²³]|lpt[0-9¹²³])", cleaned):
        cleaned = "Mesh-" + cleaned
    return cleaned or "Sculpt"


def glb_counts(path):
    """Read only the GLB header and JSON. Reject truncated or empty artifacts before publication."""
    with path.open("rb") as f:
        magic, ver, length, size, kind = struct.unpack("<4sIII4s", f.read(20))
        if (magic, ver, kind) != (b"glTF", 2, b"JSON") or length != path.stat().st_size or size > 8_000_000:
            raise ValueError("Invalid or incomplete GLB")
        doc = json.loads(f.read(size))
    prim = doc["meshes"][0]["primitives"][0]
    ac = doc["accessors"]
    vertices = ac[prim["attributes"]["POSITION"]]["count"]
    indices = ac[prim["indices"]]["count"]
    if vertices < 3 or indices < 3 or indices % 3:
        raise ValueError("Export did not produce valid triangles")
    return vertices, indices // 3


@contextmanager
def gpu_slot(cancel, report):
    """Serialize local jobs, including when Invoke uses more than one queue worker."""
    while not GPU_LOCK.acquire(timeout=0.5):
        if cancel():
            raise InterruptedError("3D generation canceled while queued")
        report("Waiting for the 3D worker", 0.0)
    try:
        yield
    finally:
        GPU_LOCK.release()


def progress_line(stage, line, resolution):
    if stage == "clay":
        match = re.search(r"CLAY (\d+) (.+)", line)
        if match:
            return match[2], min(100, int(match[1])) / 100
    if stage == "coarse":
        match = re.search(r"COARSE_PROGRESS ([0-9.]+) (.+)", line)
        if match:
            return match[2], .07 + (SHAPE_END[resolution] - .07) * float(match[1])
    if stage == "watertight":
        match = re.search(r"WATERTIGHT (\d+) (.+)", line)
        if match:
            return "WTiVo · " + match[2], .82 + .06*min(100, int(match[1])) / 100
    if stage in ("neural", "diagonal"):
        label = "UltraTex · Extra views" if stage=="diagonal" else "UltraTex · Six views"
        sample = re.search(r"ULTRATEX (\d+) (\d+)", line)
        if sample:
            i, n = map(int, sample.groups())
            if 0 < i <= n:
                return f"{label} · Step {i} of {n}", .15 + .71*i/n
        if "encoding camera" in line:
            return f"{label} · Encoding the reference", .09
        if "decoding texture" in line:
            return f"{label} · Decoding", .9
    if stage == "bake":
        for mark, title, value in (("Preparing UV", "Laying out UVs", .04),
                                   ("Fusing", "Blending camera views", .14),
                                   ("Direct coverage", "Repairing texture seams", .66),
                                   ("Embedding", "Embedding the base color", .91),
                                   ("Rendering", "Rendering the textured preview", .95)):
            if line.startswith("BAKE " + mark):
                return title, value
    if stage == "texture" and line.startswith("TEXTURE "):
        for mark, title, value in (("Initial charts", "Unwrapping the mesh", .22),
                                   ("Atlas", "Baking reference colors", .55),
                                   ("Rendering", "Rendering the textured preview", .91)):
            if mark in line:
                return title, value
    if stage == "cutout" and line.startswith("Cutout "):
        return "Separating the subject · " + line, .04
    if stage == "vecshape":
        base = .07
        span = SHAPE_END[resolution] - base
        m = re.search(r"Sampling (\d+)/(\d+)", line)
        if m:
            i, n = map(int, m.groups())
            return f"VecShape · Step {i} of {n}", base + span * .8 * i / max(1, n)
        if "Decoding" in line:
            return "VecShape · Building the surface", base + span * .83
        if "Extracting" in line:
            return "VecShape · Extracting the mesh", base + span * .97
    if stage == "refine":
        # The worker's tqdm bar uses stderr and a carriage return. The next
        # stdout event can be appended to its last line on Windows.
        m = re.search(r"PROGRESS (\d+) (\d+) (\d+)", line)
        if m:
            res, i, n = map(int, m.groups())
            if res in STAGES and res <= resolution and 0 < i <= n:
                base = SHAPE_END[resolution]
                total = sum(cost for size, cost in STAGE_COST.items() if size <= resolution)
                done = sum(cost for size, cost in STAGE_COST.items() if size < res)
                portion = (done + STAGE_COST[res] * i / n) / total
                return f"Direct3D · {res} · Step {i} of {n}", base + (.82 - base) * portion
    if stage == "mesh":
        for prefix, text, pct in [
                ("MESH Classifying", "Rebuilding the surface", .86),
                ("MESH Reducing", "Simplifying triangles", .89),
                ("MESH Rendering front", "Rendering the front view", .93),
                ("MESH Rendering side", "Rendering the side view", .94),
                ("MESH Rendering back", "Rendering the back view", .95),
                ("MESH Checking the saved surface", "Checking edges and winding", .975)]:
            if line.startswith(prefix):
                return text, pct
    return None


class WorkerMemoryError(RuntimeError):
    """A worker reported an actual GPU allocation failure."""


def worker(rt, stage, config, scratch, log, cancel, report, resolution):
    """Read progress without blocking cancellation, even while models are loading."""
    config = dict(config)
    selector = config.pop("_cuda_visible", None)
    job = scratch / f"{stage}.json"
    job.write_text(json.dumps(dict(config, comfy_root=rt.root), default=str), encoding="utf-8")
    script = "ultra_diagonal.py" if stage=="diagonal" else f"{stage}_worker.py"
    cmd = [str(rt.python(stage)), "-I" if stage in ("refine","diagonal","neural") else "-s", "-B", "-u", "-X", "utf8",
           str(WORKERS / script), "--config", str(job)]
    env = os.environ.copy()
    if selector is not None:
        env["CUDA_VISIBLE_DEVICES"] = selector
    for k in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        env.pop(k, None)
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               HF_HUB_DISABLE_PROGRESS_BARS="1", PYTHONUTF8="1", TRITON_HOME=str(rt.cache),
               TRITON_CACHE_DIR=str(rt.cache / "triton"), TORCHINDUCTOR_CACHE_DIR=str(rt.cache / "torch"))
    if cancel():
        raise InterruptedError("3D generation canceled")
    messages = queue.Queue()
    start = time.monotonic()
    log.write(f"\n--- {stage} ---\n")
    proc = subprocess.Popen(cmd, cwd=scratch, env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    close_job = track(proc, log)
    def drain():
        try:
            for line in proc.stdout:
                messages.put(line.strip())
        finally:
            messages.put(None)

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    last = ""
    gpu_oom = False
    try:
        while True:
            if cancel():
                raise InterruptedError("3D generation canceled")
            try:
                line = messages.get(timeout=0.3)
            except queue.Empty:
                continue
            if line is None:
                break
            if not line:
                continue
            last = line
            if any(marker in line.lower() for marker in
                   ("cuda out of memory", "cuda error: out of memory", "torch.cuda.outofmemoryerror",
                    "cudaerrormemoryallocation", "coarse_limit", "cublas_status_alloc_failed")):
                gpu_oom = True
            log.write(line + "\n")
            progress = progress_line(stage, line, resolution)
            if progress:
                report(*progress)
        rc = proc.wait(timeout=30)
        if rc:
            tip = " Close GPU-heavy applications or try a lower detail level." if gpu_oom else ""
            exc = WorkerMemoryError if gpu_oom else RuntimeError
            raise exc(f"{stage} failed ({rc}). {last[:500]}{tip} See {log.name}")
    finally:
        close_job()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=20)
        reader.join(timeout=5)
        if not reader.is_alive():
            proc.stdout.close()
    elapsed = round(time.monotonic() - start, 2)
    log.write(f"Finished {stage} in {elapsed}s\n")
    return elapsed


def prepare_image(image, scratch, key, mode, pairs):
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    if min(rgba.size) < 32:
        raise ValueError("Use a reference of at least 32 pixels on both sides.")
    rgba.thumbnail((4096, 4096), Image.Resampling.LANCZOS)
    lo, hi = rgba.getchannel("A").getextrema()
    if hi < 128:
        raise ValueError("The input is transparent. Use a visible foreground subject.")
    output = scratch / f"{key}.png"
    if mode == "Remove" or (mode == "Auto" and lo >= 128):
        path = scratch / f"{key}_source.png"
        if lo < 255:
            rgba = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba)
        rgba.convert("RGB").save(path, compress_level=1)
        pairs.append({"image": path, "out": output})
    else:
        if lo >= 128:
            raise ValueError("Use a PNG with a transparent background or change Background to Auto.")
        rgba.save(output, compress_level=1)
    return output


def geometry_settings(opts, policy):
    """Resolve one job without loading inactive engines or changing user seeds."""
    multi = opts.source_mode.startswith("Pixal3D")
    if opts.source_mode == "VecShape":
        coarse = 512
    else:
        default = 1536 if multi else 1024
        coarse = opts.coarse_resolution or min(default, policy.coarse_max, opts.resolution or default)
    seal = min(policy.seal_max, opts.resolution or coarse)
    tokens = 160000 if multi and policy.name == "Balanced" else policy.tokens
    return dict(coarse=coarse, tokens=tokens, direct=policy.direct, lean=policy.name=="Low VRAM",
                seal=seal, seal_points=min(policy.proxy_points, 1_500_000 if seal==512 else 12_000_000),
                seal_device="cpu" if policy.name=="Low VRAM" else "cuda")


def refinement_info(log_path):
    """Read worker diagnostics only. Keep the public record free of local paths."""
    result = {}
    with log_path.open(encoding="utf-8") as stream:
        for line in stream:
            if "REFINE_INFO " in line:
                try:
                    item = json.loads(line.split("REFINE_INFO ", 1)[1])
                    if item["weights"] in ("bf16", "w8g32") and item["compute"] in ("fp16", "bf16", "fp32"):
                        result = dict(weights=item["weights"], compute=item["compute"])
                except (ValueError, KeyError, TypeError):
                    continue
    return result


def run(image, clay, opts, output, *, runtime=None, source_glb=None, sides=None, device=None,
        report=lambda msg, pct: None, cancel=lambda: False, offload=None):
    """Persist only completed assets. Temporary source copies and dense NPZs stay inside one job."""
    rt = runtime or Runtime.local()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    reuse = source_glb is not None
    if reuse and opts.texture == "Off":
        raise ValueError("Choose a texture method for a repaint.")
    neural = opts.texture.startswith("UltraTex")
    plus = opts.texture == "UltraTex Plus"
    budget = 4 if neural or opts.watertight or opts.save_raw else 2
    if shutil.disk_usage(output).free < budget * 2**30:
        raise OSError(f"3D Studio needs at least {budget} GB of temporary space on the output drive.")
    job_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8]
    label = safe_name(opts.name)
    final = output / f"{label}-{job_id}"
    logs = output / "_logs"
    logs.mkdir(exist_ok=True)
    log_path = logs / f"{job_id}.txt"
    with gpu_slot(cancel, report), tempfile.TemporaryDirectory(prefix=".working-", dir=output,
                                                             ignore_cleanup_errors=True) as tmp:
        scratch = Path(tmp)
        assets = scratch / "assets"
        assets.mkdir()
        pairs = []
        inputs, guides = unpack(image, clay if opts.resolution and not reuse else None,
                                "VecShape" if reuse else opts.source_mode, sides)
        colors, references = [], []
        for i, (src, guide_src) in enumerate(zip(inputs, guides)):
            suffix = "" if not i else "_" + CAMERAS[i]
            colors.append(prepare_image(src, scratch, "color"+suffix, opts.background, pairs))
            references.append(colors[-1] if guide_src is src else
                              prepare_image(guide_src, scratch, "clay"+suffix, opts.background, pairs))
        color, guide = colors[0], references[0]
        multi = len(colors) == 4
        rt.check(opts, pairs, reuse=reuse)
        card, policy = None, memory.POLICIES[0]
        if not reuse or neural or pairs:
            report("Making room for the 3D models", .01)
            card, policy = memory.plan(opts.profile, device, offload)
            report(memory.description(card, policy), .015)
        limits = geometry_settings(opts, policy)
        coarse, refined = scratch / "coarse.npz", scratch / "refined.npz"
        glb = assets / f"{label}.glb"
        preview = assets / "Preview.png"
        raw = assets / f"{label}-raw.glb" if opts.save_raw and not reuse else None
        times = {}
        warnings = []
        topology = None
        if card and not card.total_mib:
            warnings.append(f"Could not measure GPU memory. Using {policy.name}.")
        finish = .946 if opts.viewer else .983
        shape_end = .06 if reuse else (.59 if plus else .68 if neural else .885 if opts.texture=="Reference" else finish)
        paint_span = finish - shape_end
        # Map each stage into the current job's progress interval. Do not consume
        # the final quarter on mesh cleanup when a full texture pass is pending.
        last = 0.
        def update(msg, pct):
            nonlocal last
            last = min(.995, max(last, pct))
            report(msg, last)

        with log_path.open("w", encoding="utf-8", buffering=1) as log:
            if card:
                log.write(memory.description(card, policy) + "\n")
            def launch(stage, *, interval=(0.,1.), **params):
                a, b = interval
                def progress(msg, value):
                    update(msg, a+(b-a)*value)
                if card and card.visible is not None:
                    params["_cuda_visible"] = card.visible
                times[stage] = worker(rt, stage, params, scratch, log, cancel, progress, opts.resolution)

            def accelerated(stage, make_params):
                # Restart only the failed worker. Completed inputs are immutable.
                nonlocal policy, limits
                while True:
                    params = make_params()
                    try:
                        launch(stage, interval=(0., shape_end), **params)
                        break
                    except WorkerMemoryError:
                        if cancel():
                            raise InterruptedError("3D generation canceled") from None
                        if stage == "coarse" and not opts.coarse_resolution and limits["coarse"] > 512:
                            previous_grid = limits["coarse"]
                            limits["coarse"] = 1024 if previous_grid == 1536 else 512
                            note = (f"Auto reduced the base grid from {previous_grid} to {limits['coarse']} "
                                    "to fit GPU memory. The selected refinement grid is unchanged.")
                            warnings.append(note)
                            log.write(note+"\n")
                            update(note, last)
                            continue
                        if opts.profile != "Auto" or policy == memory.POLICIES[0] or stage=="coarse":
                            raise
                        previous = policy
                        policy = memory.POLICIES[memory.POLICIES.index(policy)-1]
                        limits = geometry_settings(opts, policy)
                        while make_params() == params and policy != memory.POLICIES[0]:
                            policy = memory.POLICIES[memory.POLICIES.index(policy)-1]
                            limits = geometry_settings(opts, policy)
                        if make_params() == params:
                            raise
                        note = f"{stage} ran out of GPU memory on {previous.name}. Retrying with {policy.name}."
                        warnings.append(note)
                        log.write(note+"\n")
                        update(note, last)

            if pairs:
                update("Removing the background · BiRefNet", .02)
                launch("cutout", pairs=pairs)
            if not reuse:
                stages = (0.,shape_end)
                if opts.source_mode == "VecShape":
                    update("VecShape · Encoding the color image", .06*shape_end)
                    accelerated("vecshape", lambda: dict(image=color, dino_path=rt.dino, out=coarse, resolution=512,
                                seed=opts.shape_seed, steps=opts.shape_steps, lean=limits["lean"]))
                else:
                    update("Pixal3D · Encoding four views" if multi else "TRELLIS.2 · Encoding the image",
                           .06*shape_end)
                    accelerated("coarse", lambda: dict(engine="pixal3d" if multi else "trellis2", image=color,
                                **({"views": colors} if multi else {}), out=coarse, resolution=limits["coarse"],
                                seed=opts.shape_seed, structure_seed=(opts.shape_seed+14) % 2**32,
                                profile=policy.name, free_mib=card.free_mib))
                resolved = {"base_resolution": limits["coarse"], "base_profile": policy.name}
                if opts.resolution:
                    update("Direct3D · Loading refinement models", SHAPE_END[opts.resolution]*shape_end)
                    accelerated("refine", lambda: dict(image=guide, mesh=coarse, out=refined,
                                **({"views": references} if multi else {}), resolution=opts.resolution,
                                seed=opts.refine_seed, steps=opts.refine_steps, gpu_memory=limits["direct"],
                                max_tokens=limits["tokens"], sampler=opts.sampler, weights=opts.weights,
                                sharp_edges=opts.sharp_edges))
                    resolved.update(direct=limits["direct"], max_tokens=limits["tokens"], sampler=opts.sampler)
                    resolved.update(refinement_info(log_path))
                source_mesh = refined if opts.resolution else coarse
                if opts.watertight:
                    update("WTiVo · Closing the surface", .82*shape_end)
                    sealed = scratch / "sealed.npz"
                    accelerated("watertight", lambda: dict(mesh=source_mesh, out=sealed, raw_out=raw,
                                resolution=limits["seal"], proxy_points=limits["seal_points"],
                                device=limits["seal_device"], component_mode="keep_all",
                                threads=min(8, os.cpu_count() or 4)))
                    source_mesh = sealed
                    resolved.update(watertight=limits["seal"], proxy_points=limits["seal_points"],
                                    solver=limits["seal_device"])
                update("Preparing the surface and rendering views", .84*shape_end)
                audit = scratch/"topology.json" if opts.watertight else None
                launch("mesh", interval=stages, mesh=source_mesh, out=glb, preview=preview, audit=audit,
                       resolution=opts.resolution or resolved["base_resolution"], target_faces=opts.target_faces,
                       cleanup=opts.cleanup and not opts.watertight, raw_out=None if opts.watertight else raw)
                if audit:
                    topology = json.loads(audit.read_text(encoding="utf-8"))
                    if not topology["watertight"]:
                        warnings.append(f"Check the WTiVo mesh. {topology['open_edges']:,} open edges, "
                                        f"{topology['bad_edges']:,} total problem edges and "
                                        f"{topology['degenerate_faces']:,} collapsed triangles.")
            else:
                resolved = {}
            original = Path(source_glb) if reuse else glb
            geom = inspect_glb(original)
            if opts.texture != "Off":
                painted = scratch/"paint"
                painted.mkdir()
                paint = dict(mesh=original, image=color, out=painted/glb.name, preview=painted/preview.name,
                             resolution=opts.atlas)
                try:
                    if neural:
                        views = scratch/"cameras"
                        cfg = dict(mesh=original, image=color, resolution=opts.atlas, views=views,
                                   view_size=512 if opts.texture=="UltraTex Draft" else 1024,
                                   seed=opts.texture_seed, cache=rt.cache/"ultratex")
                        def paint_views(stage, begin, end, steps):
                            nonlocal policy
                            while True:
                                try:
                                    launch(stage, interval=(begin,end), steps=steps, **cfg,
                                           texture_limit=policy.texture_limit, texture_cache=policy.texture_cache)
                                    resolved[stage+"_cache_mib"] = policy.texture_cache
                                    return
                                except WorkerMemoryError:
                                    if cancel():
                                        raise InterruptedError("3D generation canceled") from None
                                    if opts.profile != "Auto" or not policy.texture_cache:
                                        raise
                                    policy = memory.POLICIES[0]
                                    note = "Auto retried UltraTex without the GPU weight cache."
                                    warnings.append(note)
                                    update(note, last)
                                    log.write(note+"\n")
                        mid = shape_end + paint_span*(.45 if plus else .65)
                        update("UltraTex · Preparing six cameras", shape_end)
                        paint_views("neural", shape_end, mid, opts.texture_steps)
                        if plus:
                            end = shape_end + paint_span*.74
                            update("UltraTex · Preparing four additional cameras", mid)
                            paint_views("diagonal", mid, end, max(2, round(opts.texture_steps*.64)))
                            mid = end
                        update("Baking the generated colors on CPU",mid)
                        launch("bake", interval=(mid,finish), views=views, view_size=cfg["view_size"],
                               diagonals=plus, color_match=opts.color_match, **paint)
                    else:
                        update("Projecting the reference onto the surface", shape_end)
                        launch("texture", interval=(shape_end,finish), **paint)
                    painted_geo = inspect_glb(paint["out"], export_map=painted/"BaseColor.png")
                    if not painted_geo["textured"] or painted_geo["triangles"] != geom["triangles"]:
                        raise ValueError("Paint output lost the texture or changed the triangle count.")
                    with Image.open(paint["preview"]) as f:
                        f.verify()
                    with Image.open(painted/"BaseColor.png") as f:
                        if f.size != (opts.atlas,opts.atlas):
                            raise ValueError("Baked map has an unexpected resolution.")
                        f.verify()
                except InterruptedError:
                    raise
                except Exception as exc:
                    if reuse or cancel():
                        raise
                    # Keep the finished clay result available for a gallery-based retry.
                    log.write(f"Texture failure: {exc}\n")
                    warnings.append(f"Texture failed. Clay saved for retry. See {log_path.name}.")
                    update(warnings[-1],finish)
                else:
                    paint["out"].replace(glb)
                    paint["preview"].replace(preview)
                    (painted/"BaseColor.png").replace(assets/"BaseColor.png")
                    geom = painted_geo
            viewer = assets/"Viewer.html" if opts.viewer else None
            display = None
            if viewer:
                update("Building a lightweight interactive preview", finish)
                proxy = scratch/"display.glb"
                try:
                    launch("proxy", mesh=glb, out=proxy, target_faces=200000, resolution=1536)
                    display = inspect_glb(proxy)
                    if display["textured"] != geom["textured"]:
                        raise ValueError("Display mesh lost its texture.")
                    write_viewer(viewer, proxy, name=label, source=geom,
                                 technique=opts.texture if geom["textured"] else "Clay")
                except InterruptedError:
                    raise
                except Exception as exc:
                    log.write(f"Compact preview failure: {exc}\n")
                    warnings.append("Compact preview unavailable. Open the GLB from Viewer.html.")
                    display = None
                    write_viewer(viewer)
        update("Checking the GLB and preview", .99)
        if raw:
            glb_counts(raw)
        with Image.open(preview) as f:
            f.verify()
        info = dict(studio_version=VERSION, studio_author=AUTHOR, options=asdict(opts), clay_reference=guide != color,
                    gpu=memory.record(card, policy) if card else None, resolved=resolved,
                    reference_views=len(colors), topology=topology,
                    **geom, model=glb.name, raw=raw.name if raw else None,
                    preview=preview.name, seconds=times, viewer=viewer.name if viewer else None,
                    display=display, warnings=warnings, base_color="BaseColor.png" if geom["textured"] else None,
                    source_export=original.parent.name if reuse else None)
        (assets / "Settings.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        if cancel():
            raise InterruptedError("3D generation canceled")
        assets.rename(final)
    return final, info
