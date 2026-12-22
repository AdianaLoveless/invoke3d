"""Set up project-owned worker interpreters. Never install into the host Python."""
import os
from pathlib import Path
import subprocess
import sys
from io_support import within

TORCH = ["torch==2.8.0+cu128", "torchvision==0.23.0+cu128"]
PROBE = """
import importlib.metadata as m, sys
for req in sys.argv[1:]:
    name, ver = req.split("==")
    try:
        if m.version(name) != ver: sys.exit(1)
    except m.PackageNotFoundError:
        sys.exit(1)
"""

def environment(ctx):
    work = within(ctx.home, ctx.home / 'temp')
    work.mkdir(parents=True, exist_ok=True)
    cache = within(ctx.home, ctx.home / 'cache')
    return dict(os.environ, TEMP=str(work), TMP=str(work), HF_HUB_OFFLINE="1",
                TRITON_HOME=str(cache), TRITON_CACHE_DIR=str(cache / 'triton'),
                TORCHINDUCTOR_CACHE_DIR=str(cache / 'torch'),
                TRANSFORMERS_OFFLINE="1", PYTHONNOUSERSITE="1")


def provision(ctx, folder, requirements, cuda):
    folder = within(ctx.home, folder)
    exe = within(ctx.home, folder / "Scripts/python.exe")
    env = environment(ctx)
    if not exe.exists():
        ctx.log(f"Creating private Python environment {folder}")
        subprocess.run([sys.executable, "-I", "-B", "-m", "venv", str(folder)], check=True, env=env)
    command = [str(exe), "-I", "-B"]
    subprocess.run(command + ["-c", "import sys; from pathlib import Path; "
                   "sys.exit(0 if sys.prefix!=sys.base_prefix and Path(sys.prefix).resolve()==Path(sys.argv[1]).resolve() "
                   "and sys.version_info[:2]==(3,12) else 'Invalid private environment')", str(folder)],
                   env=env, check=True)
    pip = command + ["-m", "pip", "--isolated", "--disable-pip-version-check"]
    def matches(pins):
        return subprocess.run(command + ["-c", PROBE, *pins], env=env).returncode == 0
    if not matches(TORCH + requirements):
        files = TORCH if matches(TORCH) else cuda()
        ctx.log("Installing worker packages from PyPI and the verified CUDA wheels")
        subprocess.run(pip + ["install", "--no-input", "--no-compile", "--only-binary=:all:",
            "--index-url", "https://pypi.org/simple", "--no-cache-dir", "--progress-bar", "off",
            *files, *requirements], env=env, check=True)
    subprocess.run(pip + ["check"], env=env, check=True)


def smoke(ctx, folder, code):
    exe = within(ctx.home, folder / "Scripts/python.exe")
    if not exe.is_file():
        raise FileNotFoundError(f"Missing private environment {exe}")
    ctx.log(f"Checking {folder.name} dependencies and CUDA")
    probe = [str(Path(__file__).with_name('check_cuda.py'))]
    if folder.name == '.runtime':
        probe.append('--triton')
    for args in (probe, ["-c", code, str(ctx.root)]):
        try:
            subprocess.run([str(exe), "-I", "-B", "-u", *args],
                           check=True, env=environment(ctx), cwd=ctx.home)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"Worker check failed in {folder}. See the diagnostic above.") from exc
