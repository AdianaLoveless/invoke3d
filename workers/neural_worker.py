"""UltraTex on six cameras. Exit before the CPU atlas pass to release all CUDA state."""
import argparse
import json
from pathlib import Path
import sys


def run(config):
    root = Path(config["comfy_root"]).resolve()
    sys.path[:] = [str(Path(__file__).resolve().parent)] + [
        p for p in sys.path if Path(p).resolve() != root
    ]
    if not (root.parent / ".invoke3d-library").is_file():
        sys.path.append(str(root.parent / "python_embeded/Lib/site-packages"))
    from ultra_neural import generate_views, check_weights
    check_weights(root)
    from studio_ultra import prepare
    from PIL import Image
    import torch
    torch.set_num_threads(4)
    out = Path(config["views"])
    out.mkdir(exist_ok=True, parents=True)
    context, buffers, ref, policy = prepare(root, config["mesh"], config["image"], out, int(config["view_size"]))
    del context
    views = generate_views(root, buffers, ref, policy, seed=int(config["seed"]), steps=int(config["steps"]),
                           cache_dir=Path(config["cache"]), limit_mib=config.get("texture_limit", 5376),
                           cache_mib=config.get("texture_cache", 0))
    for i, rgb in enumerate(views.sets[0].images):
        Image.fromarray(rgb.read()).save(out / f"view_{i}.png", compress_level=2)
    if any(key == "comfy" or key.startswith("comfy.") for key in sys.modules):
        raise RuntimeError("Unexpected graph runtime loaded in the neural worker.")
    print("ULTRATEX_READY Six color views saved.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    run(json.loads(parser.parse_args().config.read_text(encoding="utf-8-sig")))
