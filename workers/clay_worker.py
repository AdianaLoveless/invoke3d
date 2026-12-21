"""Offline Qwen Image 2.1 reference editing for 3D Studio.

Use the separately installed Comfy-Org model readers and sampling libraries.
No workflows, node registration, remote APIs, server or graph engine.
The default prompt is from PixelArtistry workflow 00, see PixelArtistry_LICENSE.txt.
"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import sys

from PIL import Image


def dimensions(w, h, size):
    ratio = math.sqrt(w / h)
    width = 32 * max(1, round(size * ratio / 32))
    height = 32 * max(1, round(size / ratio / 32))
    if max(width, height) > 4096:
        raise ValueError("Crop the subject more tightly or choose a smaller clay resolution.")
    return width, height


def libraries(root, low=False, cpu=False):
    root = Path(root).resolve()
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(root)]
    # No CLI processing by the model libraries. All settings are worker-local.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
    from comfy.cli_args import args
    args.cpu = cpu
    args.lowvram = low and not cpu
    args.reserve_vram = 1.25
    import comfy.sd as sd
    import comfy.sample as sample
    import comfy.model_management as mm
    import comfy.utils as utils
    for module in (sd, sample, mm, utils):
        if not Path(module.__file__).resolve().is_relative_to(root/"comfy"):
            raise RuntimeError("Qwen model code resolved outside the configured runtime.")
    return sd, sample, mm, utils


def load_vae(sd, utils, filename):
    state, meta = utils.load_torch_file(str(filename), safe_load=True, return_metadata=True)
    vae = sd.VAE(sd=state, metadata=meta)
    vae.throw_exception_if_invalid()
    if vae.latent_channels != 64:
        raise ValueError("Use the 64-channel Qwen Image 2.1 VAE.")
    return vae


def render(image, size, steps, seed, low, files, libs):
    import numpy as np
    import torch

    sd, sample, mm, utils = libs
    denoiser_path, encoder_path, vae_path = files
    width, height = dimensions(*image.size, size)
    background = Image.new("RGBA", image.size, "white")
    rgb = Image.alpha_composite(background, image.convert("RGBA")).convert("RGB")
    resized = rgb.resize((width, height), Image.Resampling.LANCZOS)
    pixels = torch.from_numpy(np.array(resized, dtype=np.float32) / 255.).unsqueeze(0)
    print("CLAY 5 Encoding the reference image", flush=True)
    vae = load_vae(sd, utils, vae_path)
    reference = vae.encode(pixels)
    del vae
    gc.collect()
    mm.unload_all_models()
    print("CLAY 14 Reading the subject with Qwen3-VL", flush=True)
    encoder = sd.load_clip(ckpt_paths=[str(encoder_path)], clip_type=sd.CLIPType.QWEN_IMAGE,
                           embedding_directory=[], model_options={})

    def condition(prompt):
        tokens = encoder.tokenize(prompt, images=[pixels], keep_vision=False, prevent_empty_text=True)
        encoded = encoder.encode_from_tokens_scheduled(tokens)
        return [[embedding, dict(extra, reference_latents=[reference])] for embedding, extra in encoded]

    positive = condition(Path(__file__).with_name("clay_prompt.txt").read_text("utf-8").strip())
    negative = condition("")
    del encoder
    gc.collect()
    mm.unload_all_models()
    print("CLAY 24 Loading Qwen Image 2.1", flush=True)
    model = sd.load_diffusion_model(str(denoiser_path), model_options={})
    if model is None:
        raise ValueError("This runtime could not identify the Qwen Image 2.1 checkpoint.")
    model.model_options.setdefault("transformer_options", {})["qwen_image21_cache"] = {
        "device": "cpu" if low else "auto", "dtype": "default"}
    empty = torch.zeros((1, 64, height//16, width//16), device=mm.intermediate_device())
    latent = sample.fix_empty_latent_channels(model, empty)

    def progress(i, _x0, _x, total):
        print(f"CLAY {26+int(65*(i+1)/total)} Clay · Step {i+1} of {total}", flush=True)

    values = sample.sample(model, sample.prepare_noise(latent, seed), steps, 1., "euler", "simple",
                           positive, negative, latent, seed=seed, callback=progress, disable_pbar=True)
    del model, reference, positive, negative
    gc.collect()
    mm.unload_all_models()
    print("CLAY 94 Decoding the clay image", flush=True)
    result = load_vae(sd, utils, vae_path).decode(values)
    if result.ndim == 5:
        result = result.flatten(0, 1)
    if result.ndim != 4 or result.shape[0] != 1 or result.shape[-1] not in (3, 4) or not torch.isfinite(result).all():
        raise ValueError("Qwen returned an invalid clay image.")
    return Image.fromarray(result[0].mul(255).round().clamp(0, 255).byte().cpu().numpy())


def run(config):
    root = Path(config["comfy_root"]).resolve()
    seed, size, steps = (int(config[name]) for name in ("seed", "resolution", "steps"))
    if not 0 <= seed < 2**32 or not 1 <= steps <= 50 or size not in (512, 1024, 1536):
        raise ValueError("Invalid Qwen clay settings.")
    low = config["profile"] in ("Low VRAM", "Balanced")
    libs = libraries(root, low)
    from assets import QWEN_FILES
    import torch
    models = Path(config.get("model_root", root/"models"))
    files = [models/name for name in QWEN_FILES]
    if not all(path.is_file() for path in files):
        raise FileNotFoundError("Qwen Image 2.1 requires the diffusion, Qwen3-VL and VAE checkpoints.")
    with torch.inference_mode(), Image.open(config["image"]) as image:
        result = render(image, size, steps, seed, low, files, libs)
    if any(name in sys.modules for name in ("server", "execution", "nodes")):
        raise RuntimeError("Unexpected graph host in the isolated clay process.")
    result.save(config["out"], compress_level=2)
    print("CLAY 100 Clay reference ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    run(json.loads(parser.parse_args().config.read_text(encoding="utf-8-sig")))
