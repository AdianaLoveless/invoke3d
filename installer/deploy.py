"""Place only the files listed in the distribution ZIP into a fresh Invoke nodes folder."""
import json
from pathlib import Path
import shutil
import tempfile

from io_support import relative, sha256, within

MANIFEST = Path("installer/pack.json")


def destination(pack, root):
    root = root.resolve()
    if not (root / "invokeai.yaml").is_file():
        raise ValueError(f"Choose the Invoke data folder containing invokeai.yaml. Checked {root}")
    dest = within(root, root / "nodes/invoke3d")
    if dest.resolve() == pack.resolve():
        return None
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"An existing installation is at {dest}. Back up the old folder outside "
                              "nodes before upgrading, or run Install.cmd there to manage its library.")
    if not (pack / MANIFEST).is_file():
        raise ValueError("This checkout has no ZIP manifest. Put the invoke3d folder in nodes first.")
    return dest


def install(pack, dest):
    manifest = pack / MANIFEST
    records = json.loads(manifest.read_text("utf-8"))
    if not {'Install.cmd', '__init__.py', 'installer/setup.py', 'node.py'} <= set(records):
        raise ValueError("Incomplete ZIP manifest. Extract the full package again.")
    with tempfile.TemporaryDirectory(prefix="invoke3d-stage-", dir=dest.parent.parent) as temp:
        stage = Path(temp) / "invoke3d"
        for name, digest in records.items():
            path = relative(name)
            src = within(pack, pack / path)
            target = within(stage, stage / path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, target)
            if sha256(target) != digest:
                raise ValueError(f"Package file differs from ZIP manifest: {name}. Extract a clean copy.")
        shutil.copyfile(manifest, stage / MANIFEST)
        dest.parent.mkdir(exist_ok=True)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {dest}")
        stage.rename(dest)
