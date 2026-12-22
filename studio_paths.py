"""3D Studio for Invoke. Only read local settings when a job starts."""
import json
import os
from pathlib import Path

AUTHOR = "AdianaLoveless"
VERSION = "1.2.0"
PACK = Path(__file__).resolve().parent
REFINER = "ComfyUI-Direct3D-V3-1.1-comfyui_nodes"
MARKER = ".invoke3d-library"


def standalone(root):
    return Path(root).name.lower() == "assets" and (Path(root).parent / MARKER).is_file()


def primary_python(root):
    if standalone(root):
        return root.parent / "runtime/Scripts/python.exe"
    return root.parent / "python_embeded/python.exe"


def user_dir():
    return Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local") / "Invoke3DStudio"


def config_file():
    explicit = os.environ.get("INVOKE3D_CONFIG")
    if explicit:
        return absolute(explicit, "INVOKE3D_CONFIG")
    return user_dir() / "studio.json"


def absolute(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Choose a location for {label}.")
    path = Path(os.path.expandvars(value.strip().strip('"'))).expanduser()
    if not path.is_absolute():
        raise ValueError(f"{label} needs an absolute path.")
    return path.resolve()


def settings(data):
    if not isinstance(data, dict):
        raise ValueError("Expected a settings object. Run Configure.cmd again.")
    root = absolute(data.get("asset_root"), "asset_root")
    # Accept a portable installation folder as well as its ComfyUI child.
    if (root / "ComfyUI/custom_nodes").is_dir() and not (root / "custom_nodes").is_dir():
        root = root / "ComfyUI"
    dino = absolute(data["dinov2"], "dinov2") if data.get("dinov2") else root / "models/facebook/dinov2-large"
    cache = absolute(data["cache"], "cache") if data.get("cache") else user_dir() / "cache"
    qwen = absolute(data["qwen"], "qwen") if data.get("qwen") else root / "models"
    return dict(root=root, dino=dino, cache=cache, qwen=qwen)


def read_settings():
    path = config_file()
    # Continue to read an existing private 1.0/1.1 installation in place.
    if not path.exists() and not os.environ.get("INVOKE3D_CONFIG"):
        path = PACK / "studio.json"
    if not path.is_file():
        raise FileNotFoundError("3D Studio setup is missing. Run Install.cmd in the invoke3d node pack "
                                "or use Configure.cmd for an existing library.")
    try:
        return settings(json.loads(path.read_text(encoding="utf-8-sig")))
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid 3D Studio settings in {path}. {exc}") from exc
