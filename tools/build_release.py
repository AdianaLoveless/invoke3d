"""Build the offline distribution from a clean local commit. Does not create tags or use a remote."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
DLLS = {
    "workers/mesh_native.dll": "bda9ca4fd8d651bc08af7b969b5fe19f4a4f286b92375dd780d4507b57476b02",
    "workers/proxy_meshopt.dll": "8b46582585e6919b585bf19e07863c517c161549ee08c4fa68ce0787d3c8a2bb",
    "workers/texture_native.dll": "8a6897a0e7cc8da2207d2417b69ddd2870846ad79c56586e14728671ef7b7228",
}
ROOT_FILES = {"__init__.py", "assets.py", "child_job.py", "clay.py", "configure.py", "gallery.py",
              "memory.py", "node.py", "pipeline.py", "studio_paths.py", "viewer.py", "views.py",
              "Install.cmd", "Configure.cmd", "README.md", "LICENSE", "CREDITS.md", "CITATION.cff",
              "CHANGELOG.md"}
FOLDERS = {
    "docs": {".md"}, "examples": {".py"}, "installer": {".py"}, "tests": {".py"},
    "viewer": {".html", ".js", ".css"}, "workflows": {".json"},
    "workers": {".cpp", ".hpp", ".cmd", ".txt", ".py"},
    "workers/meshoptimizer": {".h", ".cpp", ".md"},
}
IMAGES = {"docs/viewer.png", "docs/cinderback-texture.png", "docs/cinderback-clay.png"}
REQUIRED = ROOT_FILES | IMAGES | DLLS.keys() | {
    "installer/setup.py", "installer/deploy.py", "installer/models.py", "docs/STANDALONE.md",
    "docs/THIRD_PARTY.md", "workers/mesh_native.cpp", "workers/texture_native.cpp",
    "workers/meshoptimizer/simplifier.cpp", "workers/meshoptimizer/LICENSE.md",
    "workflows/3D Studio - Starter.json", "workflows/3D Studio - Direct3D.json",
}
SENSITIVE = re.compile(rb"(?i)(?:[a-z]:[\\/]Users[\\/](?!Public[\\/])|"
                       rb"(?:hf_|gh[pousr]_)[a-z0-9]{24,}|github_pat_[a-z0-9_]{28,}|"
                       rb"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reviewed(name, data):
    path = PurePosixPath(name)
    if (path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name
            or path.name.startswith(".") or len(data) > 3_000_000 or SENSITIVE.search(data)):
        raise ValueError(f"Review package entry {name}")
    if name in DLLS:
        if digest(data) != DLLS[name]:
            raise ValueError(f"Unexpected native build {name}")
    elif name in IMAGES:
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Invalid image {name}")
    else:
        if name not in ROOT_FILES and path.suffix not in FOLDERS.get(str(path.parent), ()):
            raise ValueError(f"Unexpected file {name}")
        data.decode("utf-8")
        if path.suffix == ".json":
            if not name.startswith("workflows/3D Studio - ") or not isinstance(json.loads(data), dict):
                raise ValueError(f"Invalid template {name}")
        if path.suffix == ".cmd":
            data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return data


def snapshot(commit):
    files = {}
    with ZipFile(io.BytesIO(git("archive", "--format=zip", commit))) as archive:
        for entry in archive.infolist():
            name = entry.filename
            if entry.is_dir() or name in {".gitignore", ".gitattributes"} or name.startswith((".github/", "tools/")):
                continue
            if (entry.external_attr >> 28) == 10:
                raise ValueError(f"Symlink in package {name}")
            files[name] = reviewed(name, archive.read(entry))
    if missing := REQUIRED - files.keys():
        raise ValueError(f"Missing required entries {sorted(missing)}")
    if len(set(n.lower() for n in files)) != len(files):
        raise ValueError("Filename collision on Windows")
    if sum(k.startswith("workflows/") for k in files) != 10:
        raise ValueError("Expected ten workflow templates")
    return files


def encode(files):
    manifest = {key: digest(files[key]) for key in sorted(files)}
    entries = {**files, "installer/pack.json": (json.dumps(manifest, indent=2) + "\n").encode()}
    buf = io.BytesIO()
    with ZipFile(buf, "w") as archive:
        for name in sorted(entries):
            info = ZipInfo("invoke3d/" + name, (2000, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, entries[name], compress_type=ZIP_DEFLATED, compresslevel=8)
    with ZipFile(buf) as archive:
        if archive.testzip() or any(archive.read("invoke3d/" + k) != v for k, v in entries.items()):
            raise ValueError("ZIP verification failed")
    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory outside this checkout")
    dest = parser.parse_args().output.resolve()
    if dest.is_relative_to(ROOT) or git("status", "--porcelain", "--untracked-files=all"):
        raise SystemExit("Use a clean checkout and an output directory outside the repository.")
    commit = git("rev-parse", "HEAD").decode().strip()
    files = snapshot(commit)
    version = re.search(r'^version: "(\d+\.\d+\.\d+(?:-beta\.\d+)?)"$',
                        files["CITATION.cff"].decode(), re.M).group(1)
    if ("v" + version).encode() not in files["README.md"]:
        raise ValueError("README and CITATION versions differ")
    data = encode(files)
    dest.mkdir(exist_ok=True, parents=True)
    target = dest / f"invoke3d-v{version}-windows-x64.zip"
    if target.exists() and target.read_bytes() != data:
        raise FileExistsError(f"Refusing to replace different build {target}")
    target.write_bytes(data)
    checksum = f"{digest(data)}  {target.name}\n"
    target.with_suffix(".zip.sha256").write_bytes(checksum.encode("ascii"))
    print(f"{commit}  {len(files)} files plus manifest\n{checksum}", end="")


if __name__ == "__main__":
    main()
