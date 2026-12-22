# Credits

**3D Studio for Invoke** is an independent community integration led and maintained by [@AdianaLoveless](https://github.com/AdianaLoveless). The project brings low-memory image-to-mesh generation, retexturing and an offline 3D viewer together in InvokeAI. OpenAI Codex assisted with implementation, testing and documentation.

For attribution, use **3D Studio for Invoke by @AdianaLoveless** and link to [the project repository](https://github.com/AdianaLoveless/invoke3d). The workflow author, About panel, run metadata and GLB software generator identify the integration. The software credit does not attribute anyone else's input art or generated model to the developer.

## Inspiration and components

- [PixelArtistry's Direct3D V3 workflows](https://github.com/pixelartistry/PixelArtistry-Direct3D-V3) supplied the 00–05 presets and the [clay prompt](workers/clay_prompt.txt). See the [MIT notice](workers/PixelArtistry_LICENSE.txt). The workflow JSON here was built for Invoke. The original sample artwork and graphs are excluded.
- [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) and [Pixal3D](https://huggingface.co/Comfy-Org/Pixal3D) provide the shape models. The standalone ports follow [ComfyUI](https://github.com/Comfy-Org/ComfyUI) model, camera and sampling conventions, with tiled sparse decoding, camera-aware winding recovery and isolated weight loading. See the [implementation and source notes](docs/COARSE.md).
- The optional Grey Clay model route uses [Qwen Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1), the [Qwen research license](https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE) and separately installed Comfy-Org readers and samplers. The CPU relief filter uses no weights.
- [WTiVo](https://github.com/Mstafa-awad/WTiVo-WatertightVoxel-ComfyuiNode) provides the separately installed native geometry library for reconstruction, tetrahedralization and CPU or GPU graph cuts. 3D Studio integrates the library, checks handoff geometry and audits the final simplified surface.
- [InvokeAI](https://github.com/invoke-ai/InvokeAI) supplies the host, queue, gallery and workflow editor. This is a separately maintained community project.
- DreamTech and collaborators developed [VecShape](https://github.com/DreamTechAI/VecShape) and [Direct3D V3](https://github.com/DreamTechAI/Direct3D-V3). Thanks to Mostafa Awad and contributors for the [VecShape](https://github.com/Mstafa-awad/VecShape-ComfyUI-nodes) and [Direct3D 1.1](https://github.com/Mstafa-awad/ComfyUI-Direct3D-V3-1.1-comfyui_nodes) adapters. Their [VecShape](workers/vecshape_LICENSE.txt) and [Direct3D adapter](workers/refine_LICENSE.txt) notices are preserved.
- [UltraTex](https://github.com/yiboz2001/UltraTex) by Yibo Zhang and collaborators, with [UltraTex Modular](https://github.com/Mstafa-awad/UltraTex-ComfyUI-nodes) by Mostafa Awad and contributors. The texture workers call separately installed camera, conditioning, sampling, sparse attention and baking code. See that installation's GPL-3.0 license and THIRD_PARTY_NOTICES.md.
- The [background-removal architecture](workers/birefnet_standalone.py) is adapted from [ComfyUI's BiRefNet implementation](https://github.com/Comfy-Org/ComfyUI/blob/main/comfy/background_removal/birefnet.py). It was changed to use plain PyTorch layers and SDPA. See the [GPL notice](workers/LICENSE-BiRefNet.txt) and [BiRefNet research](https://github.com/ZhengPeng7/BiRefNet).
- Arseny Kapoulkine's [meshoptimizer 1.0](https://github.com/zeux/meshoptimizer/tree/v1.0) provides the display simplifier. The [MIT notice](workers/proxy_LICENSE.txt), [source](workers/meshoptimizer/) and [build command](workers/proxy_build.cmd) are included.
- The included [trefoil generator](examples/make_demo.py) creates a procedural viewer demonstration. No reference photos, third-party sample meshes or pretrained weights were used for that illustration.
- The Cinderback documentation previews show one mesh built from an image generated in Invoke with [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo). The test used BiRefNet, VecShape, Meta DINOv2 and DINOv3, Direct3D-V3 1.1 and CPU Reference painting. See the [test settings](docs/BUILD.md#standalone-verification).

## Licenses

This pack's integration code is provided under [GNU GPL version 3 only](LICENSE). Included third-party code keeps its own notices. All three native libraries have source and rebuild instructions in this repository. See [Building and testing](docs/BUILD.md).

Review [third-party terms by installer profile](docs/THIRD_PARTY.md) before downloading models or using a result commercially. The pack contains no model weights. Meta's DINOv3 terms apply to refinement and the TRELLIS.2 and Pixal3D image encoder. UltraTex uses FLUX.2 Klein base 9B under a non-commercial model license.
