# Set up 3D Studio

## What the ZIP provides

The pack includes three Invoke nodes, three workflow templates, an offline WebGL viewer, CPU mesh and texture tools, and local adapters. No weights or Python environments are included. It targets Windows x64 with a CUDA-capable NVIDIA GPU. The development system used InvokeAI 7.0.1, an RTX 4060 with 8 GB VRAM and two Python 3.12.10 workers. Keep several GB free on the output drive in addition to the assets, compiler cache and system RAM. A 6 GB refinement preset is not a guarantee that the whole system fits on a 6 GB GPU.

**Already using the PixelArtistry low-VRAM setup?** Keep its portable installation. Close ComfyUI to free GPU memory. Check for the extra DINOv2 and UltraTex files below. Go to **Configure**. The Invoke plugin never sends a workflow to ComfyUI.

**Starting without the assets?** Obtain the runtime and components separately from the upstream projects. The directory names below are part of the interface. Use only trusted code and checkpoints. Some publishers require accounts, acceptance of terms or separate commercial permission. Do not enter model-host credentials in the plugin. It only reads local files.

## Configure

1. Install [the pack](../README.md) into Invoke's nodes directory. Keep the folder name **invoke3d**. Do not nest another copy under it.
2. Open **Configure.cmd**. Point it at the portable folder containing **python_embeded** and **ComfyUI**, or directly at the **ComfyUI** folder. Choose the directory that contains the separate DINOv2 Large model and config if needed. Leave it empty to use **models/facebook/dinov2-large**.
3. Choose **full** for all workflows. A successful check lists paths and offers to save. Confirm to write the settings. The next job reads them. Use the smaller profiles below for partial installs.
4. In Invoke, open **3D Studio · Low VRAM**. Start at 1024 with a single object. On a partial install, set the workflow options to match the available features. A profile only changes what the checker looks for.
5. Keep the three-view gallery item and original export folder if you plan to repaint or reopen a model. For the initial test leave automatic launch off and double-click **Viewer.html**. That file can be viewed on another machine without any installed models.

### Check profiles

| Profile | What it checks | Workflow settings |
| --- | --- | --- |
| full | VecShape, Direct3D 512/1024/1536 and UltraTex | All options |
| geometry | All shape and CPU tools | Set texturing to Off or Reference |
| base | VecShape and CPU tools | Choose VecShape only with Off or Reference |
| reference | CPU paint and display tools | Retexture a saved export using Reference |
| ultratex | Both texture options and display tools | Retexture a saved export without rebuilding it |
| viewer | Existing-model display tools | Create a viewer for an older gallery item |

The interactive checker uses the default background-removal path for generation and repaint. With cutout PNGs, use **--alpha-only** on the command line and select **Use alpha** inside Invoke.

### Command line

Use an ordinary Python 3.12 interpreter or Invoke's virtual environment to run the configurator. Replace the capitalized placeholder paths. Run from inside the pack.

~~~powershell
py -3.12 -I -B configure.py --assets "PORTABLE_FOLDER" --dino "DINOV2_FOLDER" --save
py -3.12 -I -B configure.py --check --verify-encoder
py -3.12 -I -B configure.py --assets "PORTABLE_FOLDER" --dino "DINOV2_FOLDER" --profile base --alpha-only --save
~~~

The optional **--cache** sets a separate compiler cache. The default settings and cache live under **%LOCALAPPDATA%\Invoke3DStudio**. Set **INVOKE3D_CONFIG** to an absolute JSON filename before starting Invoke and the configurator to isolate different installations. The new per-user file takes precedence over an existing private **studio.json** beside the old node. Save settings outside the repository. A failed check leaves the previous settings intact.

The checker validates layout and nonempty files. **--verify-encoder** adds the SHA-256 check for the tested DINOv2 Large. It does not run third-party interpreters, install dependencies, test CUDA or prove version compatibility.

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
    models/
      background_removal/birefnet.safetensors
      facebook/dinov2-large/
      VecShape_int8/
        model_index.json
        dit/
        vea/
      diffusion_models/flux-2-klein-base-9b-Q4_0.gguf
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

## Troubleshooting and removal

- **Can't find a model** — verify the spelling of the paths. The runtime expects **python_embeded**, **VecShape_int8** and **vea** exactly. Check the selected profile and the account running Invoke.
- **Out of VRAM** — close other GPU workloads, choose 512 or VecShape only and try Reference with a transparent input. First runs can take longer while kernels compile. See **outputs/3DStudio/_logs** and the run's **Settings.json**.
- **Viewer launch blocked** — desktop launch is only available for local loopback Invoke hosts without a base URL. Multiuser installations also require an Invoke administrator. Open the saved HTML file manually. The page uses a separate browser tab with WebGL 2. Avoid opening HTML from untrusted sources.
- **Remove a ZIP install** — stop Invoke and move the pack out of its nodes directory. Manually imported workflows remain in the library. Outputs and user settings stay outside the pack.
- **Remove a Git install on Windows** — Invoke 7.0.1 can fail with WinError 5 on read-only files inside the cloned pack's **.git/objects/pack** directory. Back up local changes. Before uninstalling via Nodes, open that specific folder in Explorer, select the Git pack files ending in .idx, .pack and .rev and clear Read-only in Properties. Leave other repositories alone. Alternatively stop Invoke and move the whole pack outside the nodes directory. If a failed removal already left a partial folder or stale workflows, move the leftovers out with Invoke closed and remove unwanted templates from the library after restart.
