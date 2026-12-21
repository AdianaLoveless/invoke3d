"""File lists for the optional v1.2 components. No imports of external model code."""
from pathlib import Path

WTIVO = "WTiVo-WatertightVoxel-ComfyuiNode"
WTIVO_EXTENSIONS = (
    "cppmodules.cp312-win_amd64.pyd", "cellocut_gpupr_fast.pyd",
    "cellocut_vdb_watertight.pyd", "libgmp-10.dll", "tbb12.dll", "tbbmalloc.dll",
)
QWEN_FILES = (
    "diffusion_models/qwen_image_2.1_int8_convrot.safetensors",
    "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
    "vae/qwen_image_2.1_vae_bf16.safetensors",
)
SHAPE_FILES = {
    "trellis2": "diffusion_models/trellis_2_int8_convrot.safetensors",
    "pixal3d": "diffusion_models/pixal3d_multiview_int8_convrot.safetensors",
}


def component_files(root, component, *, qwen=None):
    root = Path(root)
    models = root / "models"
    if component == "wtivo":
        folder = root / "custom_nodes" / WTIVO
        return [folder / "wtivo.py", *(folder / "build" / name for name in WTIVO_EXTENSIONS)]
    if component == "qwen":
        models = Path(qwen) if qwen else models
        return [root / "comfy" / "sd.py", root / "comfy" / "sample.py",
                root / "comfy/text_encoders/qwen_image21.py", root / "comfy/ldm/qwen_image21/model.py",
                *(models / name for name in QWEN_FILES)]
    return [models / SHAPE_FILES[component], models / "clip_vision/dino_v3_L_naf_fp32.safetensors",
            models / "vae/trellis_2_shape_vae_bf16.safetensors"]


def missing_files(files):
    return [str(f) for f in files if not f.is_file() or not f.stat().st_size]


def bf16_files(root, resolution=1536):
    return [Path(root)/"models/diffusion_models"/f"direct3d_v3_1.1_{size}_bf16.safetensors"
            for size in (512, 1024, 1536) if size <= resolution]
