"""Build a self-contained inspection view. Loading it needs no localhost service."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parent / "viewer"
MAX_EMBEDDED = 96 * 1024 * 1024


def inspect_glb(path: Path, *, export_map=None):
    """Check the first primitive and the embedded image before publishing the output."""
    with path.open("rb") as handle:
        magic, version, length, size, kind = struct.unpack("<4sIII4s", handle.read(20))
        if (magic, version, kind) != (b"glTF", 2, b"JSON") or length != path.stat().st_size or size > 8_000_000:
            raise ValueError("Incomplete GLB file")
        doc = json.loads(handle.read(size))
        if len(doc["buffers"]) != 1 or "uri" in doc["buffers"][0]:
            raise ValueError("Expected a local embedded GLB buffer")
        binary, tag = struct.unpack("<I4s", handle.read(8))
        offset = handle.tell()
        if tag != b"BIN\0" or binary + offset != length:
            raise ValueError("Invalid GLB binary length")
        prim = doc["meshes"][0]["primitives"][0]
        attrs = prim["attributes"]
        ac = doc["accessors"]
        positions = ac[attrs["POSITION"]]
        tris = ac[prim["indices"]]["count"]
        if positions["count"] < 3 or tris < 3 or tris % 3:
            raise ValueError("Export contains no valid triangles")
        result = dict(vertices=positions["count"], triangles=tris // 3, textured=False)
        mat = doc.get("materials", [{}])[prim.get("material", 0)]
        tex = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if tex is not None:
            if ac[attrs["TEXCOORD_0"]]["count"] != positions["count"]:
                raise ValueError("Texture coordinates do not match geometry")
            img = doc["images"][doc["textures"][tex["index"]]["source"]]
            view = doc["bufferViews"][img["bufferView"]]
            start = view.get("byteOffset", 0)
            length = view["byteLength"]
            if "uri" in img or view.get("buffer", 0) != 0 or start < 0 or length < 12 or start + length > binary:
                raise ValueError("Invalid embedded texture extent")
            handle.seek(offset + start)
            header = handle.read(8)
            if not (header.startswith(b"\xff\xd8\xff") or header == b"\x89PNG\r\n\x1a\n"):
                raise ValueError("Expected an embedded JPEG or PNG base color")
            if export_map is not None:
                if not header.startswith(b"\x89PNG"):
                    raise ValueError("Expected the Studio exporter to embed a PNG.")
                handle.seek(offset+start)
                with Path(export_map).open("wb") as dst:
                    while length:
                        block = handle.read(min(length, 1024*1024))
                        if not block:
                            raise ValueError("Truncated base color")
                        dst.write(block)
                        length -= len(block)
            result["textured"] = True
    return result


def write_viewer(target, proxy=None, *, name="", source=None, technique=""):
    """Embed just a display mesh. Keep the source export untouched on disk."""
    target = Path(target)
    details = dict(name=str(name), source=source or {}, technique=technique)
    if proxy:
        proxy = Path(proxy)
        if proxy.stat().st_size > MAX_EMBEDDED:
            raise ValueError("Display mesh exceeds the compact viewer budget.")
        details["display"] = inspect_glb(proxy)
    template = (ROOT / "index.html").read_text("utf-8")
    assets = {
        "STYLE": (ROOT / "style.css").read_text("utf-8"),
        "SCRIPT": (ROOT / "render.js").read_text("utf-8") + "\n" + (ROOT / "app.js").read_text("utf-8"),
        "INFO": json.dumps(details, ensure_ascii=True).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026"),
    }
    html = re.sub(r"@@(STYLE|SCRIPT|INFO)@@", lambda x: assets[x[1]], template)
    head, tail = html.split("@@MODEL@@")
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        with part.open("wb") as f:
            f.write(head.encode("utf-8"))
            if proxy:
                with proxy.open("rb") as src:
                    while data := src.read(3 * 2**18):
                        f.write(base64.b64encode(data))
            f.write(tail.encode("utf-8"))
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


def open_local_viewer(context, path, root):
    """Only a deliberate request by the local Invoke administrator can open the desktop."""
    cfg = context.config.get()
    if os.name != "nt" or cfg.host not in ("127.0.0.1", "::1", "localhost") or cfg.base_url:
        return False
    if cfg.multiuser:
        try:
            caller = context.images._viewer("3D viewer requires a local administrator")
            if not caller.is_admin:
                return False
        except (AttributeError, PermissionError):
            return False
    path = Path(path).resolve(strict=True)
    if path.name != "Viewer.html" or path.parent.parent != Path(root).resolve():
        return False
    os.startfile(str(path), "open")
    return True
