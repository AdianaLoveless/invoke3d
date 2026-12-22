"""3D Studio for Invoke. Private Windows worker installation and verification."""
from pathlib import Path
import argparse
from functools import cache
import os
import platform
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from io_support import Context
from studio_paths import VERSION, REFINER, config_file, user_dir
from configure import problems
import deploy, extras, library, models, refiner, runtimes, wheels

BASE = {"vecshape", "cutout"}
PROFILES = {
    "base": BASE,
    "geometry": BASE | {"direct"},
    "standard": BASE | {"direct", "ultratex"},
    "full": BASE | {"direct", "ultratex", "wtivo", "trellis2", "pixal3d"},
}
START = {"base": "Starter", "geometry": "Direct3D", "standard": "Low VRAM", "full": "Full Quality"}


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--interactive", action="store_true", help="Guided installation")
    mode.add_argument("--plan", action="store_true", help="Show requirements without changes (default)")
    mode.add_argument("--install", action="store_true", help="Install the selected components")
    mode.add_argument("--check", action="store_true", help="Verify existing files and worker imports without changing settings")
    parser.add_argument("--home", type=Path, default=user_dir() / "Library", help="Dedicated library, outside the node pack")
    parser.add_argument("--invoke-root", type=Path, help="Also install this ZIP's nodes into a fresh Invoke data folder")
    parser.add_argument("--source", type=Path, action="append", default=[], help="Read-only model import folder, repeatable")
    parser.add_argument("--profile", choices=PROFILES, default="base")
    parser.add_argument("--bf16", action="store_true", help="Add Direct3D BF16 to a refinement profile")
    parser.add_argument("--wtivo", action="store_true", help="Add WTiVo watertight cleanup")
    parser.add_argument("--yes", action="store_true", help="Approve the installation plan without a prompt")
    parser.add_argument("--config", type=Path, default=config_file(), help="Settings destination for this installation")
    args = parser.parse_args(argv)
    if args.interactive:
        if not args.invoke_root and HERE.parents[1].name.lower() != "nodes":
            if not (HERE.parent / deploy.MANIFEST).is_file():
                parser.error("For a source checkout, place invoke3d inside Invoke's nodes folder first.")
            root = input("Invoke data folder containing invokeai.yaml > ").strip().strip('"')
            if not root:
                parser.error("Select the Invoke data folder to install the plugin.")
            args.invoke_root = Path(os.path.expandvars(root))
        print("\n  1  Starter     VecShape, background removal, reference painting and viewer")
        print("  2  Direct3D    Starter plus INT8 refinement up to 1536")
        print("  3  Standard    Direct3D plus UltraTex neural painting")
        print("  4  Full        Standard plus TRELLIS.2, Pixal3D and WTiVo")
        print("\nOptions 2 to 4 require an approved Meta DINOv3 download. See docs/STANDALONE.md.")
        print("Options 3 and 4 include weights restricted to non-commercial use.")
        choice = input("Choose a profile [1] > ").strip() or "1"
        if choice not in {"1", "2", "3", "4"}:
            parser.error("Enter 1, 2, 3 or 4.")
        args.profile = list(PROFILES)[int(choice)-1]
        home = input(f"Library folder [{args.home}] > ").strip().strip('"')
        if home:
            args.home = Path(os.path.expandvars(home))
        source = input("Existing models or Meta download folder [Enter to skip] > ").strip().strip('"')
        if source:
            args.source.append(Path(os.path.expandvars(source)))
        args.install = True
    if args.bf16 and args.profile == "base":
        parser.error("Choose geometry, standard or full to add BF16.")
    args.home = args.home.expanduser().resolve()
    args.config = args.config.expanduser().resolve()
    args.source = [p.expanduser().resolve() for p in args.source]
    if any(not p.is_dir() for p in args.source):
        parser.error("Each model import path must be an existing directory.")
    return args


def check_layout(ctx, args):
    checks = [args.profile]
    if args.bf16:
        checks.append("bf16")
    if args.wtivo and args.profile != "full":
        checks.append("wtivo")
    errors = [msg for profile in checks for msg in problems(library.paths(ctx), profile)]
    if errors:
        raise RuntimeError("\n".join(dict.fromkeys(errors)))


def runtimes_for(ctx):
    yield ctx.home / "runtime", extras
    if "direct" in ctx.features:
        yield ctx.root / "custom_nodes" / REFINER / ".runtime", refiner


def space(ctx, extra):
    path = ctx.home
    while not path.exists():
        if path.parent == path:
            raise FileNotFoundError(f"Drive not available: {path}")
        path = path.parent
    available = shutil.disk_usage(path).free / library.GIB
    needed = 8 * sum(not (p / 'Lib/site-packages/torch/lib/torch_cuda.dll').exists()
                     for p, _ in runtimes_for(ctx))
    needed += 0 if (ctx.home / 'downloads' / next(iter(wheels.WHEELS))).exists() else 4
    needed += extra / library.GIB + 1
    ctx.log(f"Estimated additional space including workers and downloads {needed:.1f} GiB. Free {available:.1f} GiB.")
    return available >= needed


def main(argv=None):
    print(f"3D Studio {VERSION} by @AdianaLoveless | Standalone setup for Invoke")
    args = arguments(argv)
    features = set(PROFILES[args.profile])
    if args.wtivo:
        features.add('wtivo')
    if args.bf16:
        features.add('bf16')
    ctx = Context(library.validate_home(args.home), features)
    dest = None
    if args.invoke_root:
        dest = deploy.destination(HERE.parent, args.invoke_root.expanduser())
        if dest and (ctx.home.is_relative_to(dest.parent) or dest.is_relative_to(ctx.home)):
            raise ValueError("Keep the library separate from the Invoke nodes folder.")
        if dest:
            print(f"Install node pack at {dest}")
    print(f"Library {ctx.home}\nSettings {args.config}\nComponents {', '.join(sorted(features))}")
    print("Review CREDITS.md and the source terms before installation.")
    if 'ultratex' in features:
        print("UltraTex uses FLUX.2 Klein base 9B weights with non-commercial restrictions.")
    rows, manual, extra = library.plan(ctx, list(models.entries(features)), args.source)
    enough = space(ctx, extra)
    if not args.install and not args.check:
        print("Plan only. Nothing was installed.")
        return 0
    if sys.platform != 'win32' or platform.machine().lower() not in ('amd64', 'x86_64') or \
            sys.version_info[:2] != (3, 12) or sys.maxsize <= 2**32 or platform.python_implementation() != "CPython":
        raise RuntimeError("Use 64-bit CPython 3.12 on Windows x64.")
    if manual:
        raise RuntimeError("Direct3D encoder files missing. No settings changed.")
    if args.install and not enough:
        raise RuntimeError("Use a library drive with more free space.")
    if args.install:
        print("\nSetup downloads third-party code, native extensions, PyPI packages and selected weights.")
        print("It runs local worker checks and saves your settings only after the checks pass.")
        if not args.yes and input("Proceed with setup? [y/N] > ").strip().lower() not in ("y", "yes"):
            print("Cancelled before installation.")
            return 1
        with library.reserve(ctx.home):
            # Check gated files before any network requests.
            library.acquire(ctx, [r for r in rows if not r[0]['url']])
            extras.install(ctx)
            refiner.install(ctx)
            cuda = cache(lambda: wheels.fetch(ctx))
            for folder, module in runtimes_for(ctx):
                runtimes.provision(ctx, folder, module.requirements(features), cuda)
                runtimes.smoke(ctx, folder, module.smoke(features))
            library.acquire(ctx, [r for r in rows if r[0]['url']])
            check_layout(ctx, args)
            if dest:
                deploy.install(HERE.parent, dest)
                print(f"Installed node pack at {dest}")
            library.activate(ctx, args.config)
    else:
        check_layout(ctx, args)
        library.acquire(ctx, rows, check=True)
        for folder, module in runtimes_for(ctx):
            runtimes.smoke(ctx, folder, module.smoke(features))
    print("\nAll selected files and worker checks passed.")
    if args.install:
        print(f"Start Invoke and import workflows/3D Studio - {START[args.profile]}.json")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        sys.exit("\nStopped. Run setup again to resume.")
    except Exception as exc:
        sys.exit(f"\nSetup stopped: {exc}\nReview the error above. Re-run setup with the same folder to retry.")
