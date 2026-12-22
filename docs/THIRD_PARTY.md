# Third-party terms and downloads

3D Studio for Invoke ships its integration under [GPL-3.0-only](../LICENSE). The Windows ZIP includes source, workflows, the viewer, documentation and three CPU libraries. It contains **no model weights, private model library, Python environment or ComfyUI installation**. The [installer](STANDALONE.md) downloads dependencies from their publishers or imports matching local files. Each component keeps its own terms.

## Choose a profile

The pack license covers the integration. It does not establish permission to use every optional model commercially. In particular, separate commercial terms for the UltraTex adapter and decoder have not been confirmed. Check with their publisher before commercial use.

Each row adds to the preceding profile. The [model manifest](../installer/models.py) lists the exact revisions, file names, sizes and SHA-256 hashes.

| Profile | Models and terms |
| --- | --- |
| **Starter** | [VecShape INT8](https://huggingface.co/MostAadTech/VecShape_int8/blob/a0fe031d8b21b3f6e87f3127dfb1cee37de39182/LICENSE) and [BiRefNet](https://huggingface.co/Comfy-Org/BiRefNet) are marked MIT. [Meta DINOv2 Large](https://huggingface.co/facebook/dinov2-large) is Apache-2.0. Reference painting and CPU relief require no additional weights. |
| **Direct3D** | [Direct3D-V3 1.1 INT8](https://huggingface.co/visualbruno/Direct3D-V3-1.1-int8/blob/321f36f9e0838047361e90700fea70bb5612e9c2/LICENSE) is MIT. Refinement also needs [Meta DINOv3 ViT-H/16+](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m). Request access from Meta and [import the three files](STANDALONE.md). The optional [BF16 checkpoints](https://huggingface.co/Comfy-Org/Direct3D-v3) use the same encoder. |
| **Standard** | UltraTex uses [FLUX.2 Klein base 9B GGUF](https://huggingface.co/unsloth/FLUX.2-klein-base-9B-GGUF) under a **non-commercial model license**. Review the [VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-9B), [Qwen3 text encoder](https://huggingface.co/unsloth/Qwen3-8B-GGUF) and [UltraTex adapter and decoder](https://www.modelscope.ai/models/Yibo-Zhang/UltraTex) separately. |
| **Full** | [TRELLIS.2](https://huggingface.co/Comfy-Org/TRELLIS.2) and [Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) carry MIT model card labels. Their shared image encoder combines **DINOv3 ViT-L/16** under Meta's terms and [NAF](https://github.com/valeoai/NAF) under Apache-2.0. WTiVo adds code only. |

## Before using or sharing results

- **Meta DINOv3.** Read [Meta's license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md), including trade controls and end-use restrictions. Acknowledge DINOv3 when publishing research results. Redistributing DINO materials or derivatives requires following the agreement and providing a copy with them.
- **UltraTex.** [Black Forest Labs](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/blob/main/LICENSE.md) limits use of the model itself. Its separate output clause allows commercial uses of outputs subject to conditions, including restrictions on training competing models. Review the filtering or content review requirements and applicable AI disclosure rules. Obtain appropriate rights before operating the model commercially. To avoid this checkpoint, choose **Starter** or **Direct3D** and use **Reference** painting.
- **Legacy Grey Clay.** The optional [Qwen Image 2.1 license](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) limits model use to non-commercial research or evaluation unless separately authorized. Standalone Auto uses CPU relief. The Qwen3 text encoder in Standard is a different model.
- **Artwork and examples.** Verify rights to the input art, any image generators and LoRAs, and the models used at each stage. The software license grants no blanket commercial rights to assets. See [Credits](../CREDITS.md) for the origins of the documentation images.
- **Cinderback.** The input came from Krea 2 Turbo, which is only used for this example and is outside all installer profiles. The [Krea 2 Community License](https://cdn.jsdelivr.net/gh/krea-ai/krea-2@db3984fbc6e13b34c0064990fc2d95ac64d00058/assets/hf_samples/LICENSE.pdf) covers commercial use of outputs. At US$1 million or more in trailing 12-month revenue across affiliated entities under common ownership or control, commercial use requires a separate enterprise license.

## Code in the ZIP

Keep the [credits and original notices](../CREDITS.md) with copies. The standalone BiRefNet and coarse workers adapt [ComfyUI](https://github.com/Comfy-Org/ComfyUI) code under GPLv3. See the [GPL notice](../workers/LICENSE-BiRefNet.txt) and [source notes](COARSE.md). The pack also preserves MIT notices for [PixelArtistry's presets and prompt](../workers/PixelArtistry_LICENSE.txt), [VecShape](../workers/vecshape_LICENSE.txt) and the [Direct3D adapter](../workers/refine_LICENSE.txt).

The three Windows x64 libraries ship with corresponding source and [build instructions](BUILD.md). Keep the source, headers, build scripts and licenses available alongside the binaries.

| Library | Source and build script | Terms |
| --- | --- | --- |
| `mesh_native.dll` | [mesh_native.cpp](../workers/mesh_native.cpp), adjacent `mesh_*.hpp` headers and [mesh_build.cmd](../workers/mesh_build.cmd) | GPL-3.0-only |
| `texture_native.dll` | [texture_native.cpp](../workers/texture_native.cpp), adjacent `texture_*.hpp` headers and [texture_build.cmd](../workers/texture_build.cmd) | GPL-3.0-only |
| `proxy_meshopt.dll` | [meshoptimizer 1.0](../workers/meshoptimizer/) and [proxy_build.cmd](../workers/proxy_build.cmd) | [MIT](../workers/meshoptimizer/LICENSE.md) |

## Separately installed code

Some worker libraries originated as ComfyUI node packs. Standalone uses their libraries without installing or launching the ComfyUI application. Review their own notices before repackaging any installed files.

- [VecShape](https://github.com/Mstafa-awad/VecShape-ComfyUI-nodes/tree/3afe2c5b9dfb72bb77a5b35ee727d23457c8b9a8) and [Direct3D](https://github.com/Mstafa-awad/ComfyUI-Direct3D-V3-1.1-comfyui_nodes/tree/a39a64491a247454421292f9f4e64effd76c4de8) use MIT adapter licenses. The refiner includes separately licensed [Direct3D-V3 source](https://github.com/DreamTechAI/Direct3D-V3).
- [UltraTex Modular](https://github.com/Mstafa-awad/UltraTex-ComfyUI-nodes/blob/8b3715605fa5f08d4de7f858d3ba8c16f94e7b0c/THIRD_PARTY_NOTICES.md) uses GPL-3.0-only for its integration with additional notices for vendored code.
- [WTiVo](https://github.com/Mstafa-awad/WTiVo-WatertightVoxel-ComfyuiNode/blob/fb9e9ea6a7deec965d3a4bf43ba7a4a9ff3856f3/LICENSING.md) distributes its combined native build under GPL-3.0-or-later, including CGAL-based triangulation. Its compiled dependencies and original notices stay in the external library.
- See the [worker packages](../installer/extras.py), [refiner dependencies](../installer/refiner.py) and [PyTorch wheels](../installer/wheels.py) for download sources and versions. Python packages, CUDA components and the InvokeAI host retain their respective licenses.
