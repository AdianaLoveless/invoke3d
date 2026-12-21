"""CPU multi-view bake. Project the generated cameras into a glTF UV atlas."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys


def match_color(atlas, front, mask, reference, percent):
    """Move the shared palette toward the cutout, while preserving relief and fine contrast.

    Fit three smooth, bounded curves using the front camera only. Applying the
    same curves everywhere avoids introducing color shifts at camera boundaries.
    """
    import numpy as np
    from PIL import Image
    from scipy.ndimage import gaussian_filter1d
    if percent <= 0:
        return atlas
    good = np.array(Image.fromarray(mask).resize(front.shape[1::-1],Image.Resampling.NEAREST))
    sample = front[good].reshape(-1,3)
    target = reference[reference[...,3] >= 225, :3]
    if min(len(sample),len(target))<48:
        return atlas
    grid = np.arange(256, dtype=np.float32)
    q = np.array([.025,.1,.2,.35,.5,.65,.8,.9,.975])
    tables = []
    for i in range(3):
        a = np.quantile(sample[:,i],q)
        b = np.quantile(target[:,i],q)
        # Keep a soft toe and shoulder even on near-monochrome inputs.
        key = np.r_[0., a*.88+q*255*.12, 255.]
        value = np.r_[0., b*.88+q*255*.12, 255.]
        delta = gaussian_filter1d(np.interp(grid,key,value)-grid,12)
        strength = max(0.,min(1.,percent/100))
        lut = grid+np.clip(delta,-64,64)*strength
        tables.extend(np.uint8(np.clip(lut+.5,0,255)).tolist())
    return atlas.point(tables)


def run(config):
    root = Path(config["comfy_root"]).resolve()
    sys.path[:] = [str(Path(__file__).resolve().parent)] + [
        p for p in sys.path if Path(p).resolve() != root
    ]
    from studio_ultra import core, prepare
    from texture_preview import write_glb, render_preview
    import numpy as np
    from PIL import Image

    lib = core(root)
    size = int(config["resolution"])
    if size not in (1024, 2048, 4096):
        raise ValueError("Choose an atlas of 1024, 2048 or 4096 pixels.")
    views = Path(config["views"])
    ctx, gb, ref, policy = prepare(root, config["mesh"], config["image"], views, int(config["view_size"]), atlas_size=size)
    verts, normals, faces = ctx.mesh.vertices[0], ctx.normals, ctx.faces
    uv = ctx.uvs
    arrays = []
    for i in range(6):
        with Image.open(views / f"view_{i}.png") as im:
            if im.size != (gb.plan.sample_size, gb.plan.sample_size):
                raise ValueError("Generated view size does not match the camera rig.")
            arrays.append(np.array(im.convert("RGB"), dtype=np.uint8))
    collection = lib("conditions").views_from_images(np.stack(arrays).astype(np.float32) / 255,
                                                     gb, policy, task="albedo")
    front = arrays[0]
    del arrays
    rigs = (gb,)
    if config.get("diagonals"):
        from ultra_diagonal import rig
        second = rig(root, ctx, gb, policy)
        rigs += (second,)
        extra = np.ones((6,gb.plan.sample_size,gb.plan.sample_size,3),np.float32)
        for idx in range(4):
            with Image.open(views / f"view_{idx+6}.png") as im:
                extra[idx] = np.asarray(im.convert("RGB"),np.float32)/255
        views2 = lib("conditions").views_from_images(extra, second, policy, task="albedo")
        collection = lib("contracts").ViewCollection(collection.sets+(replace(views2.sets[0],guided=True),))
        del extra
    setup = lib("contracts").TextureSetup(ctx, rigs, ref, policy)
    print(f"BAKE Fusing {6 if len(rigs)==1 else 10} views at {size}px on CPU", flush=True)
    maps, coverage, report = lib("fastbake").bake_surface_maps(
        setup, collection, size, completion=True, device_preference="cpu", detail=True, coverage_only=True)
    area = report["base_color"]["observed_area_fraction"]
    print(f"BAKE Direct coverage {area:.2%}. Repairing UV borders", flush=True)
    if not np.isfinite(area) or area<=0:
        raise ValueError("No valid camera observations on this surface.")
    base, _ = lib("uv_seams").repair_padding(ctx, maps["base_color"], inplace=True)
    if not np.isfinite(base).all():
        raise ValueError("Non-finite colors in the texture atlas.")
    texture = Image.fromarray(np.uint8(np.clip(base*255+.5, 0, 255)))
    texture = match_color(texture,front,gb.masks[0].read(),ref.rgba.read(),config.get("color_match",60))
    print("BAKE Embedding texture", flush=True)
    write_glb(Path(config["out"]), verts, normals, faces, uv, texture)
    print("BAKE Rendering preview", flush=True)
    render_preview(verts, normals, faces, uv, texture, Path(config["preview"]))
    print("BAKE_COMPLETE", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    run(json.loads(parser.parse_args().config.read_text(encoding="utf-8-sig")))
