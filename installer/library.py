"""Private model library management. Source folders are always read-only."""
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

from io_support import atomic, download, relative, sha256, within
from studio_paths import MARKER, PACK, settings
from configure import write_config

ID = "Invoke3D Studio standalone library v1"
GIB = 2**30


def paths(ctx):
    cache = within(ctx.home, ctx.home / 'cache')
    return settings({"asset_root": str(ctx.root), "cache": str(cache)})


def validate_home(home):
    home = home.resolve()
    if home.is_relative_to(PACK) or home == Path(home.anchor):
        raise ValueError("Choose a dedicated library folder outside the node pack.")
    marker = home / MARKER
    if marker.exists():
        if marker.is_symlink() or marker.read_text(encoding="utf-8").strip() != ID:
            raise ValueError(f"Unrecognized library marker at {home}.")
    elif home.exists() and any(p.name != 'import' for p in home.iterdir()):
        raise ValueError(f"Choose an empty folder. Existing files at {home} are not managed by this installer.")
    if (home / "assets/comfy").exists() or (home / "assets/ComfyUI").exists():
        raise ValueError("Choose a new standalone library folder.")
    return home


@contextmanager
def reserve(home):
    import msvcrt
    validate_home(home)
    home.mkdir(parents=True, exist_ok=True)
    marker = home / MARKER
    if not marker.exists():
        with marker.open("x", encoding="utf-8") as file:
            file.write(ID + "\n")
    with marker.open("r+b") as file:
        file.seek(512)
        try:
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise RuntimeError("Another installer is using this library.") from exc
        try:
            yield
        finally:
            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)


def locate(ctx, item, sources):
    """Accept a library, models folder, or just the three files from Meta."""
    name = relative(item['path'])
    dest = within(ctx.home, ctx.root / name)
    if dest.is_file():
        return dest, dest
    choices = [name]
    if 'models' in name.parts:
        rest = Path(*name.parts[name.parts.index("models")+1:])
        choices.extend([Path('models') / rest, rest])
    if name.parent.name in ('image_encoder', 'dinov2-large'):
        choices.extend((Path(name.parent.name) / name.name, Path(name.name)))
    for src in [ctx.home / 'import', *sources]:
        for candidate in dict.fromkeys(choices):
            p = src / candidate
            if p.is_file() and p.stat().st_size == item['size']:
                return dest, p
    return dest, None


def plan(ctx, items, sources):
    rows = [(item, *locate(ctx, item, sources)) for item in items]
    manual = []
    for item, dest, src in rows:
        if src is None and item["url"] is None:
            manual.append(item)
    total = sum(row[0]['size'] for row in rows)
    transfer = 0
    extra = 0
    for f, dest, src in rows:
        if src == dest:
            continue
        needed = f['size']
        if not src and f['url']:
            part = dest.with_name(dest.name + '.part')
            if part.is_file() and not part.is_symlink() and part.stat().st_nlink == 1:
                needed -= min(needed, part.stat().st_size)
            transfer += needed
        extra += needed
    ctx.log(f"Model data {total/GIB:.2f} GiB, including an estimated {transfer/GIB:.2f} GiB to download.")
    ctx.log(f"Additional model space {extra/GIB:.2f} GiB. Local copies are checked against pinned SHA-256.")
    for source in dict.fromkeys(item['source'] for item in items):
        ctx.log(f"  {source}")
    if manual:
        ctx.log("\nDirect3D requires Meta access. Review the terms and download these exact files:")
        ctx.log(manual[0]['source'])
        for item in manual:
            ctx.log(f"  {Path(item['path']).name} ({item['size']:,} bytes)")
        ctx.log(f"Put them together in {ctx.home / 'import'} or select the folder containing them.")
        ctx.log("Run setup again, or choose Starter for VecShape without Direct3D.")
    return rows, manual, extra


def verify(item, file):
    if not file.is_file() or file.stat().st_size != item['size'] or sha256(file) != item['sha256']:
        raise ValueError(f"Missing or incorrect file {file}. Move any incorrect copy aside and retry.\n"
                         f"Expected SHA-256 {item['sha256']} from {item['source']}")


def fetch_public(ctx, item, dest):
    """Use the worker's Hub client for large public files. Keep HTTP resume for retries."""
    url = item['url']
    exe = within(ctx.home, ctx.home / 'runtime/Scripts/python.exe')
    if (url.startswith('https://huggingface.co/') and item['size'] >= 100 * 2**20
            and exe.is_file() and not dest.with_name(dest.name + '.part').exists()):
        repo, remote = url.removeprefix('https://huggingface.co/').split('/resolve/')
        rev, filename = remote.split('/', 1)
        ctx.log(f"Downloading {repo}/{filename} ({item['size'] / GIB:.2f} GiB) via Hugging Face")
        with tempfile.TemporaryDirectory(dir=ctx.home, prefix='hf-') as folder:
            env = {k: v for k, v in os.environ.items()
                   if not k.upper().startswith(('HF_', 'HUGGINGFACE_'))}
            env.update(HF_HOME=folder, HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
                       HF_HUB_DISABLE_TELEMETRY='1', HF_XET_CHUNK_CACHE_SIZE_BYTES='0',
                       HF_XET_NUM_CONCURRENT_RANGE_GETS='8')
            # Never pass a user's account token or reuse a global Hub cache.
            code = ("import sys; from huggingface_hub import hf_hub_download; "
                    "hf_hub_download(sys.argv[1], sys.argv[2], revision=sys.argv[3], "
                    "local_dir='data', token=False)")
            result = subprocess.run([str(exe), '-I', '-B', '-c', code, repo, filename, rev],
                                    cwd=folder, env=env)
            if result.returncode == 0:
                src = within(folder, Path(folder) / 'data' / relative(filename))
                verify(item, src)
                dest.parent.mkdir(parents=True, exist_ok=True)
                src.replace(dest)
                return
            ctx.log("Hub transfer failed. Retrying by direct HTTPS.")
    download(url, item['sha256'], dest, ctx.log, item['size'])


def acquire(ctx, rows, check=False):
    for item, dest, src in rows:
        if check or src == dest:
            ctx.log(f"Checking {dest.name}")
            verify(item, dest)
        elif src:
            ctx.log(f"Importing {src}")
            with atomic(dest) as tmp:
                shutil.copyfile(src, tmp)
                verify(item, tmp)
        elif item['url']:
            fetch_public(ctx, item, dest)
        else:
            raise FileNotFoundError(f"Supply {dest.name} from {item['source']}.")


def activate(ctx, dest):
    if dest.is_relative_to(PACK) or dest.is_relative_to(ctx.root):
        raise ValueError("Keep the settings file outside the node pack and assets.")
    if dest.exists():
        backup = dest.with_name(dest.name + "." + datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".bak")
        shutil.copy2(dest, backup)
        ctx.log(f"Previous settings backed up at {backup}")
    write_config(paths(ctx), dest)
    ctx.log(f"Saved settings to {dest}")
