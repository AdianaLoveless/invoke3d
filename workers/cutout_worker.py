"""BiRefNet single-image segmentation. No UI imports, model downloads or long-lived GPU state."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from birefnet_standalone import BiRefNet


@torch.inference_mode()
def segment(config):
    source = Path(config["comfy_root"]) / "models/background_removal/birefnet.safetensors"
    print("Loading BiRefNet", flush=True)
    model = BiRefNet(dtype=torch.float32, device="cpu", operations=torch.nn).eval()
    missing, extra = model.load_state_dict(load_file(str(source)), strict=False)
    required = [k for k in missing if not k.endswith("num_batches_tracked")]
    if required:
        raise ValueError(f"Incompatible BiRefNet model, missing {required[:5]}")
    model.to("cuda")
    for i, pair in enumerate(config["pairs"]):
        print(f"Cutout {i+1}/{len(config['pairs'])}", flush=True)
        with Image.open(pair["image"]) as src:
            image = src.convert("RGB")
        x = torch.from_numpy(np.array(image)).to("cuda", torch.float32).permute(2,0,1).unsqueeze(0) / 255
        x = F.interpolate(x, size=(1024,1024), mode="bicubic", antialias=True)
        x = (x * 255).clamp(0,255).round() / 255
        x = (x - x.new_tensor([.485,.456,.406])[None,:,None,None]) / x.new_tensor([.229,.224,.225])[None,:,None,None]
        logits = model(x).float()
        logits = F.interpolate(logits, size=(image.height,image.width), mode="bicubic", align_corners=False)
        alpha = (logits.sigmoid()[0,0] * 255).round().byte().cpu().numpy()
        if np.count_nonzero(alpha > 127) < 256 or alpha.min() >= 128:
            raise ValueError("Could not separate the subject. Use a transparent PNG with one complete object.")
        image.putalpha(Image.fromarray(alpha))
        image.save(pair["out"], compress_level=1)
        print(f"Mask foreground {(alpha > 127).mean():.1%}", flush=True)
    print(f"Peak allocated {torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    segment(json.loads(parser.parse_args().config.read_text(encoding="utf-8-sig")))
