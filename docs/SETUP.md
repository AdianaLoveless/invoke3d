# Existing portable installations

**New installation?** Follow [standalone setup](STANDALONE.md) to create private workers and download the assets. This page covers the older portable layout. Use **Configure.cmd** only if you intend to point the pack at an existing portable library. Both methods use the same per-user settings file by default.

## What the ZIP provides

The pack includes four Invoke nodes, ten workflows, an offline WebGL viewer, CPU mesh and texture tools and local adapters. The development system used InvokeAI 7.0.1 on Windows x64, an RTX 4060 with 8 GB VRAM, 32 GB system RAM and two Python 3.12.10 workers. Keep space for temporary data and the compiler cache. High-detail meshes, WTiVo and large source images can require substantial additional system RAM. A GPU profile controls worker memory budgets. Other applications also use VRAM.

**Already using the PixelArtistry low-VRAM setup?** Keep its portable installation. Close ComfyUI to free GPU memory. Check for the extra DINOv2 and UltraTex files below. Go to **Configure**. The Invoke plugin never sends a workflow to ComfyUI.

Some publishers require accounts, acceptance of terms or separate commercial permission. Check the [third-party terms](THIRD_PARTY.md) before use. Keep model-host credentials out of the plugin.

## Configure

1. Close Invoke. Move any old pack outside **nodes** and copy the extracted **invoke3d** folder to **nodes/invoke3d** in the data folder containing **invokeai.yaml**. Do not nest another copy under it.
2. Open **Configure.cmd**. Point it at the portable folder containing **python_embeded** and **ComfyUI**, or directly at the **ComfyUI** folder. Choose the directory that contains the separate DINOv2 Large model and config if needed. Leave it empty to use **models/facebook/dinov2-large**.
3. Choose **full** for the three base engines, WTiVo, INT8 refinement and UltraTex. The optional Qwen and BF16 files get separate checks. On an existing VecShape installation use **standard**. Confirm the paths to save. The next job reads them. A check profile controls file validation only. Choose a GPU profile in the workflow itself.
4. In Invoke, open **3D Studio · Low VRAM**. Start at 1024 with a single object. On a partial install, set the workflow options to match the available features. A profile only changes what the checker looks for.
5. Keep the three-view gallery item and original export folder if you plan to repaint or reopen a model. For the initial test leave automatic launch off and double-click **Viewer.html**. That file can be viewed on another machine without any installed models.

### Check profiles

| Profile | What it checks | Workflow settings |
| --- | --- | --- |
| full | Standard plus TRELLIS.2, Pixal3D and WTiVo | All ten templates using INT8 and CPU relief |
| standard | VecShape, Direct3D 512/1024/1536 and UltraTex | Existing 1.1 features |
| geometry | VecShape, Direct3D and CPU tools | Set texturing to Off or Reference |
| base | VecShape and CPU tools | Choose VecShape only with Off or Reference |
| trellis2 | TRELLIS.2 and INT8 Direct3D | Native Single with WTiVo and neural paint off |
| pixal3d | Four-view shape and INT8 Direct3D | Native MultiView with WTiVo and neural paint off |
| wtivo | WTiVo standalone library, extensions and audit | Add to a configured mesh engine |
| bf16 | Original 512/1024/1536 weights, DINOv3 and standalone refiner | Staged sampling with BF16 checkpoints |
| qwen | Qwen Image 2.1 model libraries and all three weights | Grey Clay Image with Qwen |
| reference | CPU paint and display tools | Retexture a saved export using Reference |
| ultratex | Both texture options and display tools | Retexture a saved export without rebuilding it |
| viewer | Existing-model display tools | Create a viewer for an older gallery item |

With cutout PNGs, use **--alpha-only** to skip the background-removal check and select **Use alpha** inside Invoke. The CPU relief helper alone requires no external models or saved settings.

### Command line

Use an ordinary Python 3.12 interpreter or Invoke's virtual environment to run the configurator. Replace the capitalized placeholder paths. Run from inside the pack.

~~~powershell
py -3.12 -I -B configure.py --assets "PORTABLE_FOLDER" --dino "DINOV2_FOLDER" --save
py -3.12 -I -B configure.py --check --verify-encoder
py -3.12 -I -B configure.py --gpu
py -3.12 -I -B configure.py --check --profile pixal3d
py -3.12 -I -B configure.py --check --profile qwen
py -3.12 -I -B configure.py --assets "PORTABLE_FOLDER" --dino "DINOV2_FOLDER" --profile base --alpha-only --save
~~~

The optional **--cache** sets a separate compiler cache. The default settings and cache live under **%LOCALAPPDATA%\Invoke3DStudio**. Set **INVOKE3D_CONFIG** to an absolute JSON filename before starting Invoke and the configurator to isolate different installations. The new per-user file takes precedence over an existing private **studio.json** beside the old node. Save settings outside the repository. A failed check leaves the previous settings intact.

The checker validates layout and nonempty files. **--verify-encoder** adds the SHA-256 check for the tested DINOv2 Large. **--gpu** uses the NVIDIA driver tool for a snapshot without loading model weights. Invoke reads its assigned CUDA device again at run time. The checker does not install dependencies or run inference.

## External asset layout

~~~text
Portable/
  python_embeded/
    python.exe
    Lib/site-packages/
  ComfyUI/
    custom_nodes/
      VecShape-ComfyUI-nodes/vecshape/
      ComfyUI-Direct3D-V3-1.1-comfyui_nodes/
        .runtime/Scripts/python.exe
        worker.py
        cudavoxelize.cp312-win_amd64.pyd
        vendor/Direct3D-V3/
        models/Direct3D-V3-1.1/
          image_encoder/
          shape_transformers_512/
          shape_transformers_1024/
          shape_transformers_1536/
      comfyui_ultratex_modular/
        core/
        vendor/sparse_attention/
      WTiVo-WatertightVoxel-ComfyuiNode/
        wtivo.py
        build/
    models/
      background_removal/birefnet.safetensors
      facebook/dinov2-large/
      VecShape_int8/
        model_index.json
        dit/
        vea/
      diffusion_models/flux-2-klein-base-9b-Q4_0.gguf
      diffusion_models/trellis_2_int8_convrot.safetensors
      diffusion_models/pixal3d_multiview_int8_convrot.safetensors
      clip_vision/dino_v3_L_naf_fp32.safetensors
      vae/trellis_2_shape_vae_bf16.safetensors
      text_encoders/Qwen3-8B-Q6_K.gguf
      loras/ultratex_flux2.safetensors
      ultratex/ultratex_flux2_decoder.pt
      vae/flux2-vae.safetensors
~~~

Each encoder, DiT, VAE decoder directory named **vea**, and refinement stage should contain **config.json** and **model.safetensors**. The Direct3D worker also checks the shared **models/Direct3D-V3-1.1** layout and the adapter's **models.json**. For the three adapters, rename the downloaded folders to the names shown above if needed. The code and weights stay in this separate tree.

### Component sources

1. Use the [portable Windows runtime](https://github.com/Comfy-Org/ComfyUI/releases) with Python 3.12 and an NVIDIA build compatible with your CUDA extensions. Newer portable builds can change Python or Torch versions. Match the [tested versions](BUILD.md) if extensions fail to load. Install the dependencies from the upstream adapters only in their corresponding external workers. Keep the Invoke environment unchanged.
2. Put [VecShape's adapter](https://github.com/Mstafa-awad/VecShape-ComfyUI-nodes) in the indicated directory. Use its INT8 DiT and FP16 VAE layout. If starting with the [original VecShape weights](https://github.com/DreamTechAI/VecShape), the adapter includes **tools/quantize_vecshape.py**. Run it with the portable interpreter, source model directory and a new **models/VecShape_int8** destination, omitting **--vae-int8**.
3. Save [DINOv2 Large](https://huggingface.co/facebook/dinov2-large) config and safetensors together. For automatic cutouts use the [Comfy-Org BiRefNet checkpoint](https://huggingface.co/Comfy-Org/BiRefNet/tree/main/background_removal). The tested file's SHA-256 is **9ab37426bf4de0567af6b5d21b16151357149139362e6e8992021b8ce356a154**.
4. Follow the Windows setup in [Mostafa Awad's Direct3D V3 1.1 adapter](https://github.com/Mstafa-awad/ComfyUI-Direct3D-V3-1.1-comfyui_nodes). Review its **setup.cmd** before running it. Its setup creates the private worker runtime and retrieves the model stages. Use the 1.1 INT8 set and the [DINOv3 ViT-H+ encoder](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m). Obtain access from the publisher if required.
5. For generated colors, use [UltraTex Modular](https://github.com/Mstafa-awad/UltraTex-ComfyUI-nodes) with its core and sparse-attention vendor modules. The tested package metadata was 2.3.16rc1. Ensure **gguf** and the rendering libraries are available in portable Python. The [UltraTex](https://github.com/yiboz2001/UltraTex) neural path needs all five files below. Only base color is generated.

| Source | File to obtain | Destination under models |
| --- | --- | --- |
| [FLUX.2 Klein base 9B GGUF](https://huggingface.co/unsloth/FLUX.2-klein-base-9B-GGUF) | Q4_0 variant | diffusion_models/flux-2-klein-base-9b-Q4_0.gguf |
| [Qwen3-8B GGUF](https://huggingface.co/unsloth/Qwen3-8B-GGUF) | Q6_K variant | text_encoders/Qwen3-8B-Q6_K.gguf |
| [Klein VAE](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/main/vae) | VAE safetensors | vae/flux2-vae.safetensors |
| [UltraTex weights](https://www.modelscope.ai/models/Yibo-Zhang/UltraTex) | flux2/lora/dit_lora.safetensors | loras/ultratex_flux2.safetensors |
| [UltraTex weights](https://www.modelscope.ai/models/Yibo-Zhang/UltraTex) | flux2/decoder.pt | ultratex/ultratex_flux2_decoder.pt |

## Additional 1.2 components

### TRELLIS.2 and Pixal3D

Use the [TRELLIS.2 model files](https://huggingface.co/Comfy-Org/TRELLIS.2/tree/main/diffusion_models) and [Pixal3D model files](https://huggingface.co/Comfy-Org/Pixal3D/tree/main). Both engines use the Pixal3D **clip_vision** and **vae** files in the layout above. Install only the diffusion checkpoint for the engine you need. Keep **torch**, **numpy**, **scipy**, **Pillow** and **safetensors** available in the portable interpreter. No ComfyUI graph or background service is involved.

Use the same Direct3D 1.1 worker described above, including **multiview.py**. For the optional original [BF16 checkpoint set](https://huggingface.co/Comfy-Org/Direct3D-v3/tree/main/diffusion_models), place **direct3d_v3_1.1_512_bf16.safetensors**, **direct3d_v3_1.1_1024_bf16.safetensors** and **direct3d_v3_1.1_1536_bf16.safetensors** in **models/diffusion_models**. Only the levels through the requested grid are needed. Auto selects a complete set for Staged sampling on Full Quality or Maximum Detail. An explicit BF16 request with missing files returns an error. Other configurations use the worker’s INT8 weights. Checkpoint precision describes stored weights. The current GPU path computes in FP16.

### WTiVo

The [WTiVo adapter](https://github.com/Mstafa-awad/WTiVo-WatertightVoxel-ComfyuiNode) supplies the standalone library and compiled extensions. Use a matching Windows Python 3.12, Torch and GPU build. Follow the adapter's own build selection instructions. The **build** directory should contain the following files.

~~~text
cppmodules.cp312-win_amd64.pyd
cellocut_gpupr_fast.pyd
cellocut_vdb_watertight.pyd
libgmp-10.dll
tbb12.dll
tbbmalloc.dll
~~~

The Low VRAM path runs the CPU graph cut. The library imports all extensions even in CPU mode. No extra neural model is needed. To skip this component, switch off **Watertight · WTiVo** and turn on **Clean mesh**. The edge report is computed on the final reduced surface before the UV unwrap creates seam vertices.

### Qwen Image 2.1

**Optional**. Review the [Qwen research license](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) before using this model. The [repacked files](https://huggingface.co/Comfy-Org/Qwen-Image-2.1) go under the model folder as follows.

~~~text
diffusion_models/qwen_image_2.1_int8_convrot.safetensors
text_encoders/qwen3vl_8b_int8_convrot.safetensors
vae/qwen_image_2.1_vae_bf16.safetensors
~~~

This isolated worker imports the model, sampling and Qwen tokenizer libraries from the external **comfy** package. Use a runtime containing **comfy/text_encoders/qwen_image21.py** and **comfy/ldm/qwen_image21/model.py**. The GGUF text encoder for UltraTex is a different model. To store Qwen on another drive, add **--qwen "OTHER_MODEL_FOLDER"** when saving settings with **--assets**. Keep the three subdirectories shown above under that folder.

## Troubleshooting and removal

- **Can't find a model** — verify the spelling of the paths. The runtime expects **python_embeded**, **VecShape_int8** and **vea** exactly. Check the selected profile and the account running Invoke.
- **Out of VRAM** — close other GPU workloads. Use Auto, set the base grid to Auto or 512, and try 512 refinement with Reference and a transparent input. If an automatic base grid is too dense, the pipeline can retry at a smaller base grid and keep the requested Direct3D resolution. An explicit base grid is respected. Large raw files may exceed the offline full-model viewer budget. The compact display still works independently. First runs can take longer while kernels compile. See **outputs/3DStudio/_logs** and **Settings.json**.
- **Viewer launch blocked** — desktop launch is only available for local loopback Invoke hosts without a base URL. Multiuser installations also require an Invoke administrator. Open the saved HTML file manually. The page uses a separate browser tab with WebGL 2. Avoid opening HTML from untrusted sources.
- **Remove a ZIP install** — stop Invoke and move the pack out of its nodes directory. Manually imported workflows remain in the library. Outputs and user settings stay outside the pack.
- **Remove a Git install on Windows** — Invoke 7.0.1 can fail with WinError 5 on read-only files inside the cloned pack's **.git/objects/pack** directory. Back up local changes. Before uninstalling via Nodes, open that specific folder in Explorer, select the Git pack files ending in .idx, .pack and .rev and clear Read-only in Properties. Leave other repositories alone. Alternatively stop Invoke and move the whole pack outside the nodes directory. If a failed removal already left a partial folder or stale workflows, move the leftovers out with Invoke closed and remove unwanted templates from the library after restart.
