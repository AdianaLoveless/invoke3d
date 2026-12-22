"""Standalone Direct3D-V3 1.1 worker and private Python 3.12 dependencies."""
from pathlib import Path

PACK = "ComfyUI-Direct3D-V3-1.1-comfyui_nodes"
REVISION = "a39a64491a247454421292f9f4e64effd76c4de8"
URL = f"https://codeload.github.com/Mstafa-awad/{PACK}/zip/{REVISION}"
SHA256 = "cd754cb024d2fac1770ff56c5433cfc57bbf54fea848734c37681ef04d304245"

# The private interpreter uses the cu128 torch/torchvision pair from wheels.py.
_RUNTIME = (
    "numpy==2.5.5", "Pillow==13.0.0", "trimesh==5.2.5",
    "transformers==4.57.6", "huggingface-hub==0.36.2", "safetensors==0.8.0",
    "scikit-image==0.26.0", "scipy==1.18.1", "tqdm==4.70.2", "timm==1.0.32",
    "kornia==0.9.2", "einops==0.8.2", "psutil==7.2.2",
    "triton-windows==3.8.0.post28", "setuptools==78.1.0",
)
_ULTRATEX = (
    "gguf==0.19.0", "moderngl==5.13.0", "glcontext==3.3.0", "threadpoolctl==3.8.0",
)


def requirements(features) -> list[str]:
    """Return pins for the private runtime shared by refinement and UltraTex."""
    if not {"direct", "bf16", "ultratex"}.intersection(features):
        return []
    return list(_RUNTIME + (_ULTRATEX if "ultratex" in features else ()))


# Keep both licenses, the stand-alone worker, its calibration data and native
# CUDA extensions. Omit the host's registration files and upstream installers.
_FILES = {
    "LICENSE", "worker.py", "coarse_input.py", "multiview.py", "flash_sdpa_compat.py",
    "cudavoxelize.cp312-win_amd64.pyd", "accel/smoothquant_amax_1536_d22.pt",
    "vendor/Direct3D-V3/LICENSE",
    "vendor/Direct3D-V3/direct3d/utils/_d3patch_sm120.cp312-win_amd64.pyd",
}


def _include(name):
    return name in _FILES or (
        name.startswith(("accel/", "vendor/Direct3D-V3/direct3d/")) and name.endswith(".py")
    )


def install(ctx):
    if getattr(ctx, "dry_run", False) or not {"direct", "bf16"}.intersection(ctx.features):
        return
    ctx.log("Installing Direct3D-V3 1.1 standalone worker and CUDA extensions")
    archive = ctx.fetch(URL, SHA256, f"direct3d-{REVISION}.zip")
    folder = ctx.root / "custom_nodes" / PACK
    ctx.extract(archive, folder, prefix=f"{PACK}-{REVISION}", include=_include)
    for name in sorted(_FILES | {"accel/__init__.py", "vendor/Direct3D-V3/direct3d/pipeline.py"}):
        if not (folder / name).is_file():
            raise RuntimeError(f"Missing required Direct3D worker file: {name}")


def smoke(features) -> str:
    """Import the selected worker libraries in isolation without loading any weights."""
    if not requirements(features):
        return ""
    code = f"""
import os, sys
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='-1', HF_HUB_OFFLINE='1')
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, {str(Path(__file__).resolve().parents[1] / 'workers')!r})
import torch, torchvision, triton, numpy, PIL.Image, safetensors, scipy, trimesh, skimage
if torch.version.cuda != '12.8':
    raise RuntimeError('The private runtime requires the CUDA 12.8 build of PyTorch.')
"""
    if {"direct", "bf16"}.intersection(features):
        code += f"""
folder = root / 'custom_nodes' / {PACK!r}
sys.path[:0] = [str(folder), str(folder / 'vendor' / 'Direct3D-V3')]
import cudavoxelize, worker, coarse_input, multiview, accel, kornia, timm
from flash_sdpa_compat import install
install()
from direct3d.models.image_encoder import DINOv3FeatureExtractor
from direct3d.models.sparse_dit import SparseDiT
from direct3d.models.checkpoint import load_denoiser
from direct3d.pipeline import Direct3DV3Pipeline
from direct3d.utils.voxelization import mesh_patches
from direct3d.utils.sparse_dc import sparse_dc_infer
from direct3d.utils.sparse_mc import sparse_mc_infer
import refine_worker, refine_native, refine_surface
"""
    if "ultratex" in features:
        code += """
import gguf, moderngl, glcontext, threadpoolctl
import studio_ultra, ultra_flux, ultra_neural, ultra_q4, ultra_vae
library = studio_ultra.core(root)
for module in ('geometry', 'contracts', 'conditions', 'render', 'runtime', 'sampling'):
    library(module)
from _studio_ultratex.vendor.sparse_attention import SparseLinearAttention
"""
    return code + """
if any(name.partition('.')[0] in {'comfy', 'comfy_api', 'comfy_extras', 'folder_paths', 'nodes'} for name in sys.modules):
    raise RuntimeError('Unexpected graph host import during the private worker check.')
print('Private worker imports passed.')
"""
