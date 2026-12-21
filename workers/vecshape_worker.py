"""Single-shot, offline VecShape INT8 worker for Invoke.

Uses the local vecshape library directly. Never loads any ComfyUI nodes, starts
a server, or downloads weights. Each neural network lives only for its phase.
The output is the raw glTF Y-up, outward-facing mesh expected by Direct3D.

The preprocessing and inference sequence follow the local VecShape adapter.
See vecshape_LICENSE.txt for its MIT license.
"""

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time


def log(message):
    print(f"[VecShape] {message}", flush=True)


def read_options(config):
    """Check the low-VRAM parameters before allocating model or GPU memory."""
    settings = dict(config)
    if not isinstance(settings.setdefault("lean", False), bool):
        raise ValueError("lean must be true or false.")
    for name, default, low, high in (
        ("seed", 42, 0, 2**64 - 1),
        ("steps", 50, 2, 200),
        ("resolution", 512, 64, 1024),
        ("chunk_size", 32768, 1, 262144),
        ("latents", 4096, 256, 16384),
        ("guidance", 5.0, 0, 20),
    ):
        value = settings.setdefault(name, default)
        allowed = (int, float) if name == "guidance" else (int,)
        if type(value) not in allowed or not low <= value <= high:
            raise ValueError(f"{name} must be between {low} and {high}, got {value!r}")
    if settings["resolution"] % 64:
        raise ValueError("VecShape resolution must be a multiple of 64.")
    for name in ("comfy_root", "image", "out", "dino_path"):
        value = settings.get(name)
        if not value or not Path(value).is_absolute():
            raise ValueError(f"{name} must be an absolute path.")
        settings[name] = Path(value)
    if settings["out"].suffix.lower() != ".npz":
        raise ValueError("VecShape output must be an .npz file.")
    root = settings["comfy_root"]
    settings["package"] = root / "custom_nodes" / "VecShape-ComfyUI-nodes"
    settings["weights"] = root / "models" / "VecShape_int8"
    for path in (
        settings["image"],
        settings["package"] / "vecshape" / "__init__.py",
        settings["weights"] / "model_index.json",
        settings["dino_path"] / "config.json",
        settings["dino_path"] / "model.safetensors",
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Missing VecShape input or dependency: {path}")
    return settings


def prepare_image(path, size):
    """Crop the foreground, composite onto white, center and square-pad."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as source:
        image = source.convert("RGBA")
    alpha = image.getchannel("A")
    bounds = alpha.getbbox()
    if bounds is None:
        raise ValueError("The image is completely transparent. Check the foreground mask.")
    # Match the original 0.1% mask coverage rule for tiny, uncertain cutouts.
    if sum(alpha.histogram()[1:]) >= 0.001 * image.width * image.height:
        image = image.crop(bounds)
    rgba = np.asarray(image)
    opacity = rgba[:, :, 3:] / 255.0
    rgb = (255 * (1 - opacity) + rgba[:, :, :3] * opacity).astype(np.uint8)
    side = max(image.size)
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(Image.fromarray(rgb), ((side - image.width) // 2, (side - image.height) // 2))
    return canvas.resize((size, size), Image.Resampling.BILINEAR)


def encode(settings, vision, image, device):
    import torch
    from torchvision.transforms import functional as tf
    from transformers import Dinov2Model

    encoder = Dinov2Model.from_pretrained(
        str(settings["dino_path"]), local_files_only=True, use_safetensors=True,
    ).eval().requires_grad_(False).to(device)
    size = vision["image_size"]
    pixels = tf.to_tensor(image).unsqueeze(0).to(device)
    with torch.autocast("cuda", torch.float16, cache_enabled=False):
        pixels = tf.resize(pixels, [size, size], antialias=True)
        pixels = tf.normalize(pixels, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
        tokens = encoder(pixels).last_hidden_state.float()
    return torch.cat([tokens, torch.zeros_like(tokens)])


def place_transformer(model, device, lean):
    """Move the DiT to the GPU, optionally streaming its largest INT8 buffers.

    Only transfer the original, intact weights. Keeping CFG batched preserves
    the shape and order of every numerical operation in the sampler.
    """
    if not lean:
        model.to(device)
        return 0
    from vecshape.models.quant import Int8Linear

    # On the released model this is 18 blocks x 2 x 36 MiB. Only one streamed
    # weight is needed at once. Never send these weights to the GPU en masse.
    host_weights = []
    total = 0
    for block in model.layers:
        for layer in block.ff.modules():
            if isinstance(layer, Int8Linear):
                host_weights.append((layer, layer.weight))
                total += layer.weight.nbytes
        if total >= 1280 * 2**20:
            break
    if not host_weights:
        raise RuntimeError("Lean sampling requires the INT8 VecShape checkpoint.")
    for layer, _ in host_weights:
        layer.weight = None  # Module.to() skips buffers temporarily marked None.
    try:
        model.to(device)
    finally:
        for layer, weight in host_weights:
            layer.weight = weight

    def stage(layer, inputs):
        layer.weight = layer.weight.to(device=inputs[0].device, non_blocking=True)

    for layer, weight in host_weights:
        def restore(module, inputs, result, host=weight):
            # The weights are read-only, so no GPU-to-CPU copy is needed.
            module.weight = host

        layer.register_forward_pre_hook(stage)
        layer.register_forward_hook(restore, always_call=True)
    return total


def sample(settings, index, condition, device):
    import torch
    from vecshape.models import VecSetDiT, attention
    from vecshape.models.checkpoint import load_model, read_config
    from vecshape.models.quant import set_matmul_mode
    from vecshape.schedulers import sample_velocity

    folder = settings["weights"] / index["dit"]
    spec = read_config(folder / "config.json")
    if condition.shape[-1] != spec["context_width"]:
        raise ValueError("Unexpected image features. The VecShape INT8 model needs DINOv2 Large.")
    model = load_model(VecSetDiT, spec, folder / "model.safetensors")
    for layer in model.modules():
        if isinstance(layer, torch.nn.Linear):
            layer.half()
    set_matmul_mode(model, "fp16_accum")
    streamed = place_transformer(model, device, settings["lean"])
    if streamed:
        log(f"Lean sampling, streaming {streamed / 2**20:.0f} MiB of INT8 weights per step")
    generator = torch.Generator(device=device).manual_seed(settings["seed"])
    noise = torch.randn(
        (1, settings["latents"], model.latent_dim), device=device, dtype=torch.float32, generator=generator,
    )
    with attention.use_backend("auto"), torch.autocast("cuda", torch.float16, cache_enabled=False):
        latents = sample_velocity(
            model, noise, condition, steps=settings["steps"], guidance_scale=settings["guidance"],
            training_timesteps=index["sampling"]["training_timesteps"],
            callback=lambda i, n: log(f"Sampling {i}/{n}"),
        )
    if not torch.isfinite(latents).all().item():
        raise ValueError("VecShape produced non-finite latents. Try a different seed or lower guidance.")
    return latents.float()


def decode(settings, index, latents, device):
    import importlib.util
    import torch
    from vecshape.models import ShapeVAEDecoder, attention
    from vecshape.models.checkpoint import load_model, read_config
    from vecshape.utils.mesh import SurfaceGrid

    folder = settings["weights"] / index["vae_decoder"]
    if not folder.is_dir():
        folder = settings["weights"] / "vea"  # Released INT8 checkpoint uses this spelling.
    spec = read_config(folder / "config.json")
    model = load_model(ShapeVAEDecoder, spec["architecture"], folder / "model.safetensors").to(device)
    grid = SurfaceGrid(**dict(spec["mesh"], resolution=settings["resolution"],
                              query_budget=settings["chunk_size"], band_width=0.95))
    queried = 0
    last = time.monotonic()

    def report(count):
        nonlocal queried, last
        queried += count
        if time.monotonic() - last > 3:
            log(f"Decoding surface, {queried:,} samples")
            last = time.monotonic()

    backend = "sage" if importlib.util.find_spec("sageattention") else "auto"
    torch.backends.cuda.matmul.allow_fp16_accumulation = True
    with attention.use_backend(backend), torch.autocast("cuda", torch.float16, cache_enabled=False):
        features = model((1.0 / spec["latent_scale"]) * latents + spec["latent_shift"])
        volume = grid.sample(model.field, features, callback=report)
    return grid, volume


def save_mesh(path, mesh):
    """Keep the raw axes and winding. Never expose an incomplete archive."""
    import numpy as np

    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices) or not np.isfinite(vertices).all():
        raise ValueError("VecShape returned empty or invalid vertices.")
    if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces) or faces.dtype.kind not in "iu"
            or faces.min() < 0 or faces.max() >= len(vertices) or len(vertices) > np.iinfo(np.int32).max):
        raise ValueError("VecShape returned empty or invalid triangles.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temp:
        pending = Path(temp.name)
    try:
        np.savez(pending, vertices=vertices, faces=faces.astype(np.int32, copy=False))
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
    log(f"Saved {len(vertices):,} vertices and {len(faces):,} triangles to {path}")


def run(config):
    settings = read_options(config)
    # The embedded interpreter's ._pth also adds the ComfyUI app folder. Drop it.
    root = settings["comfy_root"].resolve()
    sys.path[:] = [str(settings["package"])] + [p for p in sys.path if Path(p).resolve() != root]
    os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_PROGRESS_BARS="1", TQDM_DISABLE="1")
    log("Starting local INT8 worker")
    import torch
    from vecshape.models.checkpoint import read_config

    if not torch.cuda.is_available():
        raise RuntimeError("VecShape requires CUDA. Check the selected worker Python and NVIDIA driver.")
    device = torch.device("cuda", torch.cuda.current_device())
    index = read_config(settings["weights"] / "model_index.json")
    vision = index["conditioning"]
    image = prepare_image(settings["image"], vision.get("canvas_size", 1024))

    def phase(title, operation, *args):
        log(title)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        result = operation(*args)
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) / 2**30
        reserve = torch.cuda.max_memory_reserved(device) / 2**30
        log(f"{title} took {time.perf_counter() - start:.1f}s, peak PyTorch allocation {peak:.2f} GiB, "
            f"reserved {reserve:.2f} GiB")
        gc.collect()
        torch.cuda.empty_cache()
        return result

    with torch.no_grad():
        condition = phase("Encoding image", encode, settings, vision, image, device)
        latents = phase("Sampling shape", sample, settings, index, condition, device)
        del condition
        grid, field = phase("Decoding shape", decode, settings, index, latents, device)
        del latents
        mesh = phase("Extracting surface", grid.extract, field)
    save_mesh(settings["out"], mesh)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    run(json.loads(parser.parse_args().config.read_text(encoding="utf-8-sig")))
