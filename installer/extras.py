"""Fetch verified worker libraries. No upstream node entry points or setup scripts run."""
from pathlib import Path
import os
import subprocess
import tempfile

if __package__:
    from .io_support import sha256
else:
    from io_support import sha256


# GitHub codeload revision, ZIP SHA-256, and local name used by the workers.
_VECSHAPE = 'VecShape-ComfyUI-nodes'
_WTIVO = 'WTiVo-WatertightVoxel-ComfyuiNode'
_ULTRA = 'comfyui_ultratex_modular'
_SOURCES = {
    'vecshape': (_VECSHAPE, '3afe2c5b9dfb72bb77a5b35ee727d23457c8b9a8',
                 '538c6b4c4cb336eedbde9057244f24b77fb6f21e513a6ac830a4a1bc2f5ff205', _VECSHAPE),
    'ultratex': ('UltraTex-ComfyUI-nodes', '8b3715605fa5f08d4de7f858d3ba8c16f94e7b0c',
                 'abc01fb7aa804a15cdf8ac0284478fb919983c7f9b73ed9ded6e54f17511de49', _ULTRA),
    'wtivo': (_WTIVO, 'fb9e9ea6a7deec965d3a4bf43ba7a4a9ff3856f3',
              '6eeb210e6012839c03bd9c32c84f88bd4a064f8fd6af20609a0e9d6b9399cb78', _WTIVO),
}


def requirements(features):
    """Primary worker only. The launcher manages the CUDA stack and separate refiner."""
    pins = ['numpy==2.5.5', 'Pillow==13.0.0', 'scipy==1.18.1', 'scikit-image==0.26.0',
            'safetensors==0.8.0']
    if 'vecshape' in features:
        pins += ['transformers==5.27.1', 'huggingface_hub==2.8.0', 'tokenizers==0.23.3',
                 'tqdm==4.70.2']
    if 'wtivo' in features:
        pins += ['trimesh==5.2.5']
    if 'ultratex' in features:
        pins += ['moderngl==5.13.0', 'glcontext==3.3.0', 'psutil==7.2.2',
                 'threadpoolctl==3.8.0', 'einops==0.8.2', 'gguf==0.19.0']
    return pins


def smoke(features):
    """Run with primary Python -I -B -c <code> <assets>. No model reads or GPU work."""
    code = f"""
import os, sys
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='-1', HF_HUB_OFFLINE='1')
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, {str(Path(__file__).resolve().parents[1] / 'workers')!r})
print('Checking primary worker libraries', flush=True)
import torch, torchvision, numpy, PIL.Image, scipy.ndimage, skimage.measure, safetensors.torch
"""
    if 'cutout' in features:
        code += 'import birefnet_standalone\n'
    if 'vecshape' in features:
        code += f"""
print('Checking VecShape and DINOv2, including CPU surface extraction', flush=True)
sys.path.insert(0, str(root / 'custom_nodes' / {_VECSHAPE!r}))
from transformers import Dinov2Model
from vecshape.models import VecSetDiT, ShapeVAEDecoder, attention
from vecshape.models.checkpoint import read_config, load_model
from vecshape.models.quant import Int8Linear
from vecshape.schedulers import sample_velocity
from vecshape.utils.mesh import SurfaceGrid
field = torch.full((8, 8, 8), -1.0)
field[2:6, 2:6, 2:6] = 1.0
if not len(SurfaceGrid().extract(field, backend='cpu').faces):
    raise RuntimeError('VecShape could not extract a test surface')
"""
    if 'ultratex' in features:
        code += """
print('Checking UltraTex camera and texture libraries', flush=True)
import studio_ultra, moderngl, glcontext, psutil, threadpoolctl, einops, gguf
library = studio_ultra.core(root)
for module in ('geometry', 'contracts', 'conditions', 'render', 'runtime', 'fastbake',
               'uv_seams', 'bake', 'guidance', 'sampling'):
    library(module)
"""
    if 'wtivo' in features:
        code += """
print('Checking WTiVo native libraries', flush=True)
import watertight_worker
watertight_worker._backend(root, 'cpu')
"""
    return code + """
if any(name.partition('.')[0] in {'comfy', 'comfy_api', 'comfy_extras', 'folder_paths'} for name in sys.modules):
    raise RuntimeError('Unexpected graph host dependency in worker import test')
print('Primary worker imports passed')
"""


# Upstream ships the multi-generation build inside an archive. The loose
# .pyd files in the outer ZIP target only RTX 50 series cards.
_RAR = 'ForNonBlackwellgpu(rtx50 and below).rar'
_NATIVE = {
    'cellocut_gpupr_fast.pyd': 'ffa5a1e166048548ee9ec70a19a350376528c5d25f3541c2bce3e3c2db8a0251',
    'cellocut_vdb_watertight.pyd': '9d3414e637e40fee1b76a874229e04376908edcebb74ce5c14db831f3fc9c4ee',
    'cppmodules.cp312-win_amd64.pyd': '047db2173c8d141d320089689b2ac88feda80adb5dec44d8b15b1650a2ed5b47',
    'libgmp-10.dll': '2e95a24e93a069c9c7e1801f42cb47d93a7b58886f1c91366205383ef41d7a0c',
    'tbb12.dll': 'e8aff3cfbcaa6dea3e0727ea0673715873273c6b0920b9eaf48a6faae0ff1f8f',
    'tbbmalloc.dll': '75ff31b8548d5c6a70d33e6cd59099c743ad890a8806f957a9e19140c5cfb80d',
}


def _native_valid(directory):
    return all((directory / name).is_file() and sha256(directory / name) == digest
               for name, digest in _NATIVE.items())


def _install_native(ctx, pack):
    build = pack / 'build'
    if _native_valid(build):
        return
    archive = build / _RAR
    if sha256(archive) != 'a1f0112b66e76d5506e659d94b7058855d1c8c1eb7479e8669b447b5c3f73af8':
        raise ValueError('WTiVo compatibility archive failed verification')
    tar = Path(os.environ['SystemRoot']) / 'System32' / 'tar.exe'
    with tempfile.TemporaryDirectory() as stage:
        try:
            subprocess.run([str(tar), '-xf', str(archive), '-C', stage,
                            *['build/' + name for name in _NATIVE]], check=True, timeout=120)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f'Windows tar could not unpack WTiVo. Extract {archive} '
                               f'into {pack} with 7-Zip and retry, or omit WTiVo.') from exc
        extracted = Path(stage) / 'build'
        if not _native_valid(extracted):
            raise ValueError('WTiVo native library verification failed')
        for name in _NATIVE:
            ctx.copy(extracted / name, build / name)


def _include(feature, name):
    if name == 'LICENSE':
        return True
    if feature == 'vecshape':
        return name.startswith('vecshape/') and name.endswith('.py')
    if feature == 'ultratex':
        return (name == 'THIRD_PARTY_NOTICES.md' or name.startswith('vendor/licenses/')
                or name in ('vendor/UPSTREAM_LICENSE', 'vendor/__init__.py',
                            'vendor/sparse_attention/LICENSE.txt', 'vendor/sparse_attention/PATCHES.md')
                or name.startswith(('core/', 'vendor/sparse_attention/')) and name.endswith('.py'))
    if feature == 'wtivo':
        return (name in ('wtivo.py', 'NOTICE', 'LICENSING.md', 'build/' + _RAR,
                         'build/CELLOCUT-BACKEND-LICENSE-Apache-2.0.txt')
                or name.startswith('LICENSES/'))
    return False


def install(ctx):
    for feature, (repo, rev, digest, folder) in _SOURCES.items():
        if feature not in ctx.features:
            continue
        ctx.log(f'Installing {feature} worker library ({rev[:12]})')
        prefix = f'{repo}-{rev}'
        archive = ctx.fetch(f'https://codeload.github.com/Mstafa-awad/{repo}/zip/{rev}',
                            digest, prefix + '.zip')
        pack = ctx.root / 'custom_nodes' / folder
        ctx.extract(archive, pack, prefix=prefix, include=lambda name, key=feature: _include(key, name))
        if feature == 'wtivo':
            _install_native(ctx, pack)
