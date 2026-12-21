"""Offline UltraTex camera preparation shared by the two short-lived texture workers."""
from pathlib import Path
from dataclasses import replace
import importlib
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
from PIL import Image


def core(root):
    """Use only the installed geometry and model libraries, outside their graph host."""
    root = Path(root).resolve()
    sys.path[:] = [str(Path(__file__).resolve().parent)] + [
        part for part in sys.path if Path(part).resolve() != root
    ]
    source = root / "custom_nodes" / "comfyui_ultratex_modular"
    if not (source / "core/contracts.py").is_file():
        raise FileNotFoundError(f"UltraTex libraries are missing from {source}. Try Reference texture.")
    name = "_studio_ultratex"
    if name not in sys.modules:
        pkg = ModuleType(name)
        pkg.__path__ = [str(source)]
        sys.modules[name] = pkg
    return lambda module: importlib.import_module(f"{name}.core.{module}")


def prepare(root, mesh_path, image_path, scratch, view_size=512, *, atlas_size=None):
    library = core(root)
    geometry = library("geometry")
    contracts = library("contracts")
    image = library("conditions")
    render = library("render")
    if view_size not in (512, 768, 1024):
        raise ValueError("Choose a view size of 512, 768 or 1024.")
    policy = contracts.RuntimePolicy(str(Path(scratch).resolve() / "camera_cache"),
                                     max_vram_mb=5376, gpu_headroom_mb=1024,
                                     system_headroom_mb=3072, ram_cache_mb=192)
    from texture_preview import load_glb
    v, n, f, uv, _ = load_glb(mesh_path)
    mesh = SimpleNamespace(vertices=v[None], faces=f[None], normals=n[None],
                           uvs=uv[None] if uv is not None else None)
    ctx, _ = geometry.prepare_geometry(mesh, policy=policy, normal_mode="preserve")
    plan = geometry.plan_views(ctx, max(1024, view_size * 2), view_size)
    print(f"CAMERAS Preparing six {view_size}px views of {len(f):,} faces", flush=True)
    gbuffer, _ = render.render_gbuffers(ctx, plan, policy)
    with Image.open(image_path) as im:
        rgb = np.array(im.convert("RGBA"), np.float32) / 255
    reference = image.prepare_reference(rgb[None], None, gbuffer, policy)
    if atlas_size is not None:
        print("BAKE Preparing UV charts", flush=True)
        if ctx.uvs is None:
            from texture_atlas import Atlas
            with Atlas(v, ctx.normals, ctx.faces, int(atlas_size)) as atlas:
                print(f"BAKE {atlas.chart_count} UV charts", flush=True)
                vertices = v[atlas.indices]
                normals = ctx.normals[atlas.indices]
                faces, uv = atlas.faces, atlas.uvs
                geom = SimpleNamespace(vertices=vertices[None], normals=normals[None],
                                       faces=faces[None], uvs=uv[None])
                ctx = replace(ctx, mesh=geom, vertices=ctx.vertices[atlas.indices], faces=faces, uvs=uv,
                              normals=normals, atlas_id=library("runtime").fingerprint("studio-uv", uv, faces))
        geometry.validate_uv(ctx)
    if any(name == "comfy" or name.startswith("comfy.") for name in sys.modules):
        raise RuntimeError("Unexpected graph runtime loaded in the texture worker.")
    return ctx, gbuffer, reference, policy
