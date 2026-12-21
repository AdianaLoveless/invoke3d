"""Link a queue-authorized gallery preview to its local 3D Studio export."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import tempfile

from PIL import Image

from .pipeline import Runtime, gpu_slot, worker
from .viewer import inspect_glb, open_local_viewer, write_viewer


def export_root(context):
    config = context.config.get()
    return (config.outputs_path or (config.root_path / "outputs")) / "3DStudio"


def checksum(path):
    digest = sha256()
    with path.open("rb") as file:
        while data := file.read(1024*1024):
            digest.update(data)
    return digest.hexdigest()


def bind(folder, image_name):
    viewer = folder/"Viewer.html"
    data = dict(preview=image_name, viewer_sha256=checksum(viewer) if viewer.is_file() else None)
    (folder/"Gallery.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def resolve(context, field):
    """Never accept an arbitrary local filename or trust an imported metadata path."""
    name = field.image_name
    dto = context.images.get_dto(name)  # enforces queue-user read permission
    meta = context.images.get_metadata(name)
    data = (meta.root if meta else {}).get("studio3d")
    asset = data.get("asset") if isinstance(data, dict) else None
    if not isinstance(asset, str) or not re.fullmatch(
            r"(?P<label>[\w-]{1,48})-[0-9]{8}-[0-9]{6}-[0-9a-f]{8}/(?P=label)\.glb", asset):
        raise ValueError("Choose the three-view preview saved in the gallery by 3D Studio.")
    root = export_root(context).resolve()
    model = root/asset
    folder = model.parent
    if not model.is_file() or model.resolve() != model or folder.resolve().parent != root:
        raise FileNotFoundError("This gallery item’s GLB is missing. Restore its original 3DStudio export folder.")
    for filename in ("Preview.png","Settings.json","Viewer.html","Gallery.json"):
        if (folder/filename).resolve() != folder/filename:
            raise ValueError("Unexpected file link in the saved model folder.")
    settings = json.loads((folder/"Settings.json").read_text("utf-8"))
    if settings.get("model") != model.name or settings.get("preview") != "Preview.png":
        raise ValueError("The saved GLB and run settings do not match.")
    saved = {}
    if (folder/"Gallery.json").is_file():
        saved = json.loads((folder/"Gallery.json").read_text("utf-8"))
        if saved.get("preview") != dto.image_name:
            raise ValueError("Use the original 3D Studio gallery item, not a copy or re-upload.")
    elif settings.get("studio_version") == "1.0.0":
        # Exports made by the original plugin predate the local gallery binding.
        with Image.open(folder/"Preview.png") as source:
            authorized = context.images.get_pil(name)
            if source.size != authorized.size or source.convert("RGB").tobytes()!=authorized.convert("RGB").tobytes():
                raise ValueError("Gallery pixels do not match this legacy export.")
    else:
        raise ValueError("Missing local Gallery.json. Restore the original export folder.")
    return model, settings, dto, saved


def ensure_viewer(context, model, info, dto, saved):
    """Only open a known local viewer. Recreate legacy or missing viewers from the GLB."""
    folder = model.parent
    target = folder/"Viewer.html"
    if target.is_file() and saved.get("viewer_sha256")==checksum(target):
        return target
    logs = folder.parent/"_logs"
    logs.mkdir(exist_ok=True)
    report = context.util.signal_progress
    cancel = context.util.is_canceled
    with gpu_slot(cancel,report), tempfile.TemporaryDirectory(dir=folder.parent,prefix=".view-") as tmp:
        report("Creating a lightweight display mesh",.15)
        proxy = Path(tmp)/"display.glb"
        with (logs/(folder.name+"-viewer.txt")).open("a",encoding="utf-8") as log:
            worker(Runtime.local(),"proxy",dict(mesh=model,out=proxy,target_faces=200000,resolution=1536),
                   Path(tmp),log,cancel,report,0)
        report("Saving the offline viewer",.9)
        if cancel():
            raise InterruptedError("3D viewer canceled")
        metadata = inspect_glb(model)
        write_viewer(Path(tmp)/"Viewer.html",proxy,name=model.stem,source=metadata,
                     technique=info["options"].get("texture","Clay") if metadata["textured"] else "Clay")
        (Path(tmp)/"Viewer.html").replace(target)
        bind(folder,dto.image_name)
    return target


def launch(context, viewer):
    try:
        if open_local_viewer(context,viewer,export_root(context)):
            return "Opened the interactive viewer."
    except (AttributeError, OSError, RuntimeError, PermissionError) as exc:
        context.logger.warning(f"3D Studio could not open the desktop viewer: {exc}")
    return "Open Viewer.html in the export folder on this PC."
