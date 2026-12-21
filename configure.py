"""Check existing Windows runtimes and save per-user 3D Studio settings. No downloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from studio_paths import PACK, REFINER, VERSION, config_file, read_settings, settings

DINO_SHA256 = "399fba97a95f22c36834418bc69373364a99af3a1153da1c0fb31db567c92e23"


def populated(path):
    return path.is_file() and path.stat().st_size > 0


def problems(paths, profile="full", verify=False, alpha=False):
    root, dino = paths["root"], paths["dino"]
    custom = root / "custom_nodes"
    direct = custom / REFINER
    models = root / "models"
    workers = PACK / "workers"
    if sys.platform != "win32" or os.environ.get("PROCESSOR_ARCHITECTURE","").lower() not in ("amd64","x86"):
        yield "This build targets Windows x64 with an NVIDIA GPU."
    required = [root.parent / "python_embeded/python.exe", workers / "proxy_meshopt.dll",
                PACK / "viewer/app.js", PACK / "viewer/render.js", PACK / "viewer/index.html",
                PACK / "viewer/style.css"]
    if profile != "viewer":
        required += [workers / "texture_native.dll"]
        if not alpha:
            required += [models / "background_removal/birefnet.safetensors"]
    if profile in ("base", "full", "geometry"):
        required += [workers / "mesh_native.dll", custom / "VecShape-ComfyUI-nodes/vecshape/__init__.py",
                     models / "VecShape_int8/model_index.json"]
        for folder in (dino, models / "VecShape_int8/dit", models / "VecShape_int8/vea"):
            required += [folder / "config.json", folder / "model.safetensors"]
        if verify and populated(dino / "model.safetensors"):
            with (dino / "model.safetensors").open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != DINO_SHA256:
                    yield "DINOv2 weight differs from the version tested with this release."
    if profile in ("geometry", "full", "ultratex"):
        required.append(direct / ".runtime/Scripts/python.exe")
    if profile in ("geometry", "full"):
        required += [direct / "worker.py", direct / "cudavoxelize.cp312-win_amd64.pyd"]
        if not (direct / "vendor/Direct3D-V3/direct3d").is_dir():
            yield f"Restore the Direct3D libraries under {direct / 'vendor'}"
        choices = [models / "Direct3D-V3-1.1", direct / "models/Direct3D-V3-1.1"]
        data = {}
        if (direct / "models.json").is_file():
            data = json.loads((direct / "models.json").read_text("utf-8-sig"))
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object in the Direct3D models.json.")
        if data.get("model_dir"):
            choices.insert(0,direct / Path(data["model_dir"]).expanduser())
        encoders = [p / "image_encoder" for p in choices] + [
            models / "Direct3D-V3/image_encoder",
            custom / "ComfyUI-Direct3D-V3/models/Direct3D-V3/image_encoder"]
        if data.get("image_encoder"):
            encoders.insert(0,direct / Path(data["image_encoder"]).expanduser())
        def complete(folder):
            return all(populated(folder / part) for part in ("model.safetensors","config.json"))
        if not any(map(complete,encoders)):
            yield f"Missing Direct3D DINOv3 image encoder. Check {encoders[-3]}"
        for res in (512,1024,1536):
            options = [base / n for base in choices for n in (f"shape_transformers_{res}",f"{res}_1.1",str(res))]
            if not any(map(complete,options)):
                yield f"Missing Direct3D 1.1 stage {res} in {direct / 'models/Direct3D-V3-1.1'} or shared models."
    if profile in ("ultratex","full"):
        required += [custom / "comfyui_ultratex_modular" / f"core/{key}.py" for key in
                     ("conditions","contracts","fastbake","geometry","runtime","sampling","render","uv_seams")]
        required += [custom / "comfyui_ultratex_modular/vendor/sparse_attention/__init__.py"]
        required += [models / name for name in (
            "diffusion_models/flux-2-klein-base-9b-Q4_0.gguf", "text_encoders/Qwen3-8B-Q6_K.gguf",
            "vae/flux2-vae.safetensors", "loras/ultratex_flux2.safetensors", "ultratex/ultratex_flux2_decoder.pt")]
        if not (root.parent / "python_embeded/Lib/site-packages/gguf").is_dir():
            yield "Missing gguf in the portable Python runtime."
    for path in required:
        if not populated(path):
            yield f"Missing or empty file {path}"


def write_config(paths, destination):
    resolved = destination.resolve()
    if resolved.is_relative_to(PACK.resolve()):
        raise ValueError("Keep the private settings file outside the node pack.")
    destination.parent.mkdir(parents=True,exist_ok=True)
    paths["cache"].mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryFile(dir=paths["cache"]):
        pass
    data = dict(asset_root=str(paths["root"]), dinov2=str(paths["dino"]), cache=str(paths["cache"]))
    with tempfile.NamedTemporaryFile(mode="w", dir=destination.parent, delete=False, encoding="utf-8") as out:
        out.write(json.dumps(data,indent=2)+"\n")
    part = Path(out.name)
    try:
        part.replace(destination)
    finally:
        part.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--interactive",action="store_true")
    action.add_argument("--save",action="store_true",help="Write settings after a successful check.")
    action.add_argument("--check",action="store_true",help="Validate without saving. This is the default.")
    parser.add_argument("--assets",help="Portable asset root or its ComfyUI folder")
    parser.add_argument("--dino",help="DINOv2 Large folder if stored separately")
    parser.add_argument("--cache",help="Optional writable compiler cache folder")
    parser.add_argument("--profile",choices=("full","geometry","base","reference","ultratex","viewer"),default="full")
    parser.add_argument("--alpha-only",action="store_true",help="Skip BiRefNet checks for transparent input.")
    parser.add_argument("--verify-encoder",action="store_true")
    args=parser.parse_args()
    print(f"3D Studio {VERSION} by @AdianaLoveless | local file check")
    if args.interactive:
        print("Point this pack at your existing assets. See docs/SETUP.md for the required layout.")
        args.assets = input("Portable installation or ComfyUI folder (Enter to check saved settings) > ").strip()
        if args.assets:
            args.dino = input("DINOv2 Large folder (Enter for models/facebook/dinov2-large) > ").strip()
        args.profile = input("Profile [full, geometry, base, reference, ultratex, viewer] (Enter for full) > ").strip() or "full"
        if args.profile not in ("full","geometry","base","reference","ultratex","viewer"):
            parser.error("Unknown profile")
    if args.assets:
        paths=settings(dict(asset_root=args.assets,dinov2=args.dino,cache=args.cache))
    else:
        if args.dino or args.cache or args.save:
            parser.error("Supply --assets to change settings.")
        paths=read_settings()
    print("Assets",paths["root"])
    print("DINOv2",paths["dino"])
    print("Cache",paths["cache"])
    missing = list(problems(paths,args.profile,args.verify_encoder,args.alpha_only))
    if missing:
        for message in missing:
            print("-",message)
        print("Settings unchanged. See docs/SETUP.md or check a smaller profile.")
        return 1
    print(f"Required files found for {args.profile}. No GPU jobs started.")
    save=args.save
    if args.interactive and args.assets:
        save=input(f"Save settings to {config_file()}? [y/N] ").lower().strip() in ("y","yes")
    if save:
        write_config(paths,config_file())
        print(f"Saved {config_file()}. The next job reads the new paths.")
    else:
        print("Settings unchanged.")
    return 0


if __name__=="__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, EOFError, TypeError) as error:
        print("Setup stopped.",error,file=sys.stderr)
        sys.exit(1)
