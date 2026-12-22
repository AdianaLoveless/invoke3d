"""Generate a same-camera clay reference. The CPU option needs no model installation."""
import tempfile
from pathlib import Path
import uuid

from PIL import Image, ImageFilter, ImageOps

from . import memory
from .studio_paths import standalone
from .assets import component_files, missing_files
from .pipeline import Runtime, gpu_slot, worker, WORKERS


def relief(image, strength, size):
    """Suppress color, emphasize small luminance features and retain the silhouette.

    This is a deterministic filter. It cannot distinguish a printed pattern
    from real raised detail and does not create unseen geometry.
    """
    import numpy as np

    src = ImageOps.exif_transpose(image).convert("RGBA")
    src.thumbnail((size, size), Image.Resampling.LANCZOS)
    alpha = src.getchannel("A")
    if alpha.getextrema()[1] < 128:
        raise ValueError("Choose a visible subject for the clay reference.")
    luma = ImageOps.grayscale(src)
    if strength:
        base = Image.composite(luma, Image.new("L", src.size, 128), alpha)
        values = np.asarray(base, dtype=np.float32)
        radius = max(1., max(src.size) / 640)
        fine = np.asarray(base.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32)
        broad = np.asarray(base.filter(ImageFilter.GaussianBlur(radius*5)), dtype=np.float32)
        # A small directional emboss and two scales of local contrast.
        dy, dx = np.gradient(fine)
        relief = 1.3*(values-fine) + .55*(fine-broad) + np.clip((dx+dy)*radius*.48, -22, 22)
        result = values + (strength / 100.) * (relief + (126-values)*.24)
        luma = Image.fromarray(np.uint8(np.clip(result, 0, 255)))
    return Image.merge("RGBA", (luma, luma, luma, alpha))


def qwen_missing(rt):
    if standalone(rt.root):
        raise FileNotFoundError("Standalone clay uses CPU relief. Select Auto or CPU relief.")
    files = [rt.python("clay"), WORKERS/"clay_worker.py", WORKERS/"clay_prompt.txt",
             *component_files(rt.root, "qwen", qwen=rt.qwen)]
    return missing_files(files)


def make(image, *, method, strength, size, steps, seed, profile, output, report, cancel,
         offload, device, runtime=None):
    if method not in ("Auto", "CPU relief", "Qwen Image 2.1") or profile not in memory.PROFILES:
        raise ValueError("Choose a known clay method and memory profile.")
    if size not in (512, 1024, 1536) or not 0 <= strength <= 100 or not 1 <= steps <= 50:
        raise ValueError("Invalid clay resolution, strength or steps.")
    if min(image.size) < 32:
        raise ValueError("Choose a reference at least 32 pixels on each side.")
    if cancel():
        raise InterruptedError()
    reason = ""
    if method != "CPU relief":
        try:
            rt = runtime or Runtime.local()
            missing = qwen_missing(rt)
            if missing:
                raise FileNotFoundError("Qwen Image 2.1 is missing local files. Select CPU relief or supply " +
                                        " | ".join(missing))
        except FileNotFoundError:
            if method != "Auto":
                raise
            reason = "Qwen Image 2.1 is not configured"
        else:
            with gpu_slot(cancel, report):
                card, policy = memory.plan(profile, device, offload)
                if method == "Auto" and policy.name == "Low VRAM":
                    reason = "Low VRAM profile"
                else:
                    report("Qwen Image 2.1 · "+memory.description(card, policy), .02)
                    logs = Path(output)/"_logs"
                    logs.mkdir(exist_ok=True, parents=True)
                    path = logs/("clay-"+uuid.uuid4().hex[:12]+".txt")
                    with tempfile.TemporaryDirectory(dir=output, prefix=".working-", ignore_cleanup_errors=True) as tmp:
                        scratch = Path(tmp)
                        src, target = scratch/"reference.png", scratch/"clay.png"
                        source = ImageOps.exif_transpose(image).convert("RGBA")
                        if source.getchannel("A").getextrema()[1] < 128:
                            raise ValueError("Choose a visible subject for the clay reference.")
                        source.thumbnail((4096, 4096), Image.Resampling.LANCZOS)
                        source.save(src)
                        params = dict(image=src, out=target, resolution=size, steps=steps, seed=seed,
                                      model_root=rt.qwen or rt.root/"models",
                                      profile=policy.name, _cuda_visible=card.visible)
                        with path.open("w", encoding="utf-8", buffering=1) as log:
                            worker(rt, "clay", params, scratch, log, cancel, report, size)
                        with Image.open(target) as result:
                            return result.copy(), dict(method="Qwen Image 2.1", seed=seed, steps=steps,
                                                       gpu=memory.record(card, policy))
    report("CPU relief" + (" · " + reason if reason else ""), .1)
    result = relief(image, strength, size)
    if cancel():
        raise InterruptedError()
    return result, dict(method="CPU relief", strength=strength, reason=reason)
