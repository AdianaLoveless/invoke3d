"""Generate four guided 45-degree albedo views from the first six cameras.

Run as a fresh Direct3D Python process after neural_worker.py. The CPU baker
can import rig() without importing torch or starting a model.
"""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys


def rig(root, ctx, first_gbuffer, policy):
    """Create the 45-degree rig, keeping the two unused grid slots inactive."""
    import numpy as np
    from studio_ultra import core

    library = core(root)
    first = first_gbuffer.plan
    if first.geometry_id != ctx.geometry_id:
        raise ValueError("The diagonal pass requires the same mesh as the six main cameras.")
    plan = library("geometry").plan_views(ctx, first.render_size, first.sample_size, yaw=45.0)
    rendered, _ = library("render").render_gbuffers(ctx, plan, policy)
    runtime = library("runtime")
    off = runtime.Store(policy).put(np.zeros((plan.render_size, plan.render_size), dtype=np.bool_))
    plan = replace(plan, active_indices=(0, 1, 2, 3),
                   identity=runtime.fingerprint("studio-four-diagonals-v1", plan.identity))
    return replace(rendered, plan=plan, masks=rendered.masks[:4] + (off, off))


def _guides(root, ctx, first, second, policy, output):
    import numpy as np
    from PIL import Image
    from studio_ultra import core

    library = core(root)
    size = first.plan.sample_size
    rgb = np.empty((6, size, size, 3), dtype=np.float32)
    for i in range(6):
        with Image.open(output / f"view_{i}.png") as im:
            if im.size != (size, size):
                raise ValueError(f"Primary view {i} must be {size} px square.")
            rgb[i] = np.asarray(im.convert("RGB"), dtype=np.float32) / 255
    views = library("conditions").views_from_images(rgb, first, policy, task="albedo")
    del rgb
    baker = library("bake")
    guide = library("guidance")
    guide_size = guide.guide_atlas_size(size)
    print(f"CAMERAS Building a {guide_size}px guide from six views", flush=True)
    atlas, _ = baker.prepare_atlas(ctx, first, guide_size, policy)
    colors, _, seen, confidence, holes, _ = baker.bake_map(
        atlas, views.sets[0], "base_color", policy, gutter=0, blend_mode="detail_preserving"
    )
    fixed, _, _ = baker.repair_atlas(colors, holes, atlas, "normal_aware_surface", 8)
    initial, keep = guide.reproject_atlas(ctx, second, fixed, seen, confidence)
    print(f"CAMERAS Reprojected {np.count_nonzero(keep):,} protected pixels into four diagonal views.",
          flush=True)
    return initial, keep


def run(config):
    root = Path(config["comfy_root"]).resolve()
    sys.path[:] = [str(Path(__file__).resolve().parent)] + [
        p for p in sys.path if Path(p).resolve() != root
    ]
    if not (root.parent / ".invoke3d-library").is_file():
        sys.path.append(str(root.parent / "python_embeded/Lib/site-packages"))
    from ultra_neural import generate_views, check_weights
    from studio_ultra import prepare
    from PIL import Image
    import torch

    check_weights(root)
    torch.set_num_threads(4)
    out = Path(config["views"])
    ctx, first, ref, policy = prepare(root, config["mesh"], config["image"], out,
                                      int(config["view_size"]), atlas_size=int(config["resolution"]))
    second = rig(root, ctx, first, policy)
    initial, keep = _guides(root, ctx, first, second, policy, out)
    del first, ctx
    views = generate_views(root, second, ref, policy, seed=(int(config["seed"]) + 1) % 2**63,
                           steps=int(config["steps"]), cache_dir=Path(config["cache"]), guided=True,
                           init_images=initial, keep_masks=keep, denoise=.55,
                           limit_mib=config.get("texture_limit", 5376), cache_mib=config.get("texture_cache", 0))
    for i in second.plan.active_indices:
        Image.fromarray(views.sets[0].images[i].read()).save(out / f"view_{i + 6}.png", compress_level=2)
    if any(key == "comfy" or key.startswith("comfy.") for key in sys.modules):
        raise RuntimeError("Unexpected graph runtime loaded in the diagonal worker.")
    print("ULTRATEX_READY Four additional guided color views saved.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    run(json.loads(parser.parse_args().config.read_text(encoding="utf-8-sig")))
