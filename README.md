# 3D Studio for Invoke

**By [@AdianaLoveless](https://github.com/AdianaLoveless)** · v1.2.0-beta.1 · Community node pack for InvokeAI 7 · Windows x64 / NVIDIA

Turn a picture into a textured **GLB** directly from an Invoke workflow. You can also supply four matching views, repaint an existing mesh or inspect it in an offline 3D viewer. Invoke manages the queue and gallery. The pack runs each stage locally in a separate worker. **No ComfyUI installation is required.**

![Cinderback, a horned turtle, seen from three angles after reference painting](docs/cinderback-texture.png)

**Cinderback** · Three views of one mesh from the standalone queue test. The input was a single image generated in Invoke with [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo). VecShape built the shape, Direct3D-V3 1.1 refined it using Meta DINOv3, and CPU Reference painting projected the colors. [See the unpainted mesh](docs/cinderback-clay.png) · [Test settings and limitations](docs/BUILD.md#standalone-verification)

## Make your first model

Start with **Starter** for one-image generation without a gated download. You need Windows x64, Python 3.12 x64, an NVIDIA GPU with a CUDA 12.8 capable driver and about 22 GiB of free disk space. We tested InvokeAI 7.0.1 on an RTX 4060 with 8 GB VRAM and 32 GB system RAM.

1. Start Invoke once, then close it. Extract **invoke3d-v1.2.0-beta.1-windows-x64.zip** from GitHub Releases. Keep the **invoke3d** folder intact. For a source checkout, follow the [standalone guide](docs/STANDALONE.md).
2. Run **invoke3d/Install.cmd**. Point it to the Invoke data folder containing **invokeai.yaml**. Select **Starter** and a separate library folder. Review the download plan and [third-party terms](docs/THIRD_PARTY.md) before accepting. The ZIP includes [native extensions](docs/BUILD.md) and excludes pretrained models. Setup downloads dependencies and weights into a private library outside Invoke.
3. Restart Invoke. Choose **Workflow → … → Import from JSON** and open **nodes/invoke3d/workflows/3D Studio - Starter.json**. Select one complete subject on a plain background. Click **Invoke**.
4. Find the three-view preview in the gallery. Open the dated folder under **outputs/3DStudio** for your GLB and **Viewer.html**. Keep the gallery item and folder to reopen or repaint the model.

**Want refinement or neural textures?** The [installer profiles](docs/STANDALONE.md#pick-a-profile) determine which tools you have. Direct3D and higher require access to a gated Meta encoder. Standard and Full include UltraTex with a non-commercial FLUX.2 Klein base 9B checkpoint. The GPU profile in Invoke only sets memory budgets. It cannot install missing tools.

**Upgrading?** Close Invoke and move the old pack outside **nodes** before installing. Reimport templates to see new fields. Existing personal copies keep their original form layouts. See [recovery and removal](docs/STANDALONE.md#recovery-upgrades-and-removal) or [existing portable installations](docs/SETUP.md).

## What to expect

Use a full, unobstructed subject against a simple background. A transparent PNG can bypass background removal. An optional clay image guides refinement. For an accurate back or side shape, supply a turnaround. A single reference leaves unseen surfaces to the model.

**Beta coverage.** Cinderback took about six minutes of worker time on the test PC with 512 refinement, 200,000 triangles and a 1024 texture. That run used verified local weights. Separate worker tests covered TRELLIS.2, four-view Pixal3D, WTiVo CPU cleanup and six-view UltraTex Draft. See [tested settings and limits](docs/BUILD.md#standalone-verification) before trying higher quality settings. Testing on other PCs is welcome.

## Workflows

If the templates do not appear, open **Workflow → … → Import from JSON** and choose a file below. When adding the standalone **Image to GLB** node to an existing graph, enable **Save to Gallery** and choose a texture method. The standalone node defaults to clay for compatibility.

| Workflow | What to give it | What it does |
| --- | --- | --- |
| [Starter](workflows/3D%20Studio%20-%20Starter.json) | One image. | Builds a VecShape mesh, projects colors from the reference and saves a viewer. |
| [Direct3D](workflows/3D%20Studio%20-%20Direct3D.json) | One image, optional clay guide. | Adds 1024 Direct3D refinement with reference painting. |
| [Grey Clay Image](workflows/3D%20Studio%20-%20Grey%20Clay%20Image.json) | A color image. | Saves a same-view CPU relief image in the gallery. Use the original color image and this separate clay guide in a generation workflow. |
| [Full Quality](workflows/3D%20Studio%20-%20Full%20Quality.json) | One image, optional clay guide. | TRELLIS.2, three Direct3D grids up to 1536, staged LCM at 15 steps, WTiVo and a second raw GLB. Switch to VecShape if preferred. |
| [Pixal3D MultiView](workflows/3D%20Studio%20-%20Pixal3D%20MultiView.json) | Four views of the same object. | Uses all views during base generation and Direct3D refinement, then runs WTiVo. |
| [Low VRAM](workflows/3D%20Studio%20-%20Low%20VRAM.json) | A color image of one complete subject. A clay view at the same angle is optional. | Builds a mesh, refines it at 512 and 1024, cleans it, paints it from six views, and saves the GLB, preview and viewer. |
| [Watertight + Texture](workflows/3D%20Studio%20-%20Watertight%20+%20Texture.json) | A color image, optional clay guide. | VecShape and Direct3D to 1536, WTiVo, 500,000 target triangles, ten UltraTex views and 2048 base color. |
| [Native Single or MultiView](workflows/3D%20Studio%20-%20Native%20Single%20or%20MultiView.json) | One image or four views. | TRELLIS.2 or Pixal3D and staged refinement. CPU cleanup avoids the WTiVo dependency. Switch refinement to 1024 for a smaller job. |
| [Retexture](workflows/3D%20Studio%20-%20Retexture.json) | The original three-view item from the Invoke gallery and a color reference from the same angle. | Paints another copy. Skips VecShape and Direct3D and leaves the original model in place. |
| [Open Viewer](workflows/3D%20Studio%20-%20Open%20Viewer.json) | The original three-view item from the Invoke gallery. | Opens the model on the local Invoke PC. Builds a missing viewer for a v1.0 export without rerunning model inference. |

Click **Invoke**. A mesh job adds a three-view PNG to the gallery. The model and files are in a dated subfolder of **outputs/3DStudio**. Keep the original gallery item and its export folder together for the two reuse workflows. A re-uploaded PNG loses the original gallery association.

### Four-view input

Use **front, left, back, right**. In the left view the subject faces the left edge of the picture. Keep pose, relative size and camera height consistent. Supply a horizontal strip with clear gaps, a 2 × 2 sheet in reading order, or four separate images. For separate images, put the front image in the main field and populate the three other fields. With a sheet, the optional clay guide must use the same layout. In separate mode a clay guide replaces the front reference alone.

The strip splitter looks for three blank gutters and otherwise uses equal widths. If a view is clipped, switch to four separate images. Pixal3D uses the four real views for geometry. UltraTex generates its own texture views from the mesh and front color image.

### Grey Clay Image

**CPU relief** preserves the original silhouette and emphasizes local luminance differences. It may retain printed patterns or shadows. Auto uses CPU relief on standalone installations. The optional [Qwen Image 2.1 editor](docs/SETUP.md#qwen-image-21) requires a separately configured legacy environment. It can change details. A matching existing clay image also works.

## Choose a texture

On Starter and Direct3D installations, switch **Retexture** to **Reference** before running it. UltraTex needs Standard or Full.

| Texturing | Use it for |
| --- | --- |
| UltraTex · 6 views · 1024 | Default in Low VRAM and Retexture. Six generated views and a 2048 × 2048 color map. |
| UltraTex · 10 views · 1024 | Adds four guided diagonal views after the first pass. Useful on folds, overhangs and limbs. Costs more time. |
| UltraTex · Quick · 512 | Six lower-resolution views for faster tests. Try a 1024 map. |
| Reference · CPU | Projects visible colors and estimates hidden areas from nearby colors and surface details. Thin features and the back can smear. A transparent cutout also skips GPU background removal in Auto mode. |
| Off · Clay | Skips painting and exports geometry only. Available on Image to GLB. |

**Texture size** controls the final UV map. 1024, 2048 and 4096 are supported. A larger map uses more CPU time, RAM and disk, and cannot recover details absent from the camera views. **UltraTex steps** defaults to 6. Change **Texture seed** to try a different result without changing the shape. **Match source colors** defaults to 60%. Set it to 0 to keep the generated palette.

The GLB contains UV coordinates and an embedded sRGB base-color texture. Shading uses constant roughness and metallic values. Separate normal, roughness and metallic maps are outside this build. UV seams add vertex copies. For a connected editing mesh in Blender, enable **Merge Vertices** in the glTF importer. Inspect the reverse, seams and thin features before production use.

## Inspect without running another model

Invoke keeps a still preview in the gallery. A separate WebGL 2 tab lets you rotate and inspect the mesh without modifying Invoke's interface or keeping a server running.

![The offline viewer displaying a teal ceramic trefoil with gold and ivory inlay](docs/viewer.png)

*This viewer demonstration uses the [procedural trefoil](examples/make_demo.py).*

**Save Viewer.html** writes a self-contained interactive preview. Double-click it in the export folder. Choose **Open on this PC** to launch a browser tab automatically after generation. Automatic launch is limited to local loopback Invoke sessions, with an administrator account in multiuser mode. You can always open the saved file yourself. **Off** skips building a viewer.

The initial view targets 200,000 triangles with a map up to 1536 pixels. The final GLB keeps its full detail.

- Drag to orbit, right-drag to pan, scroll or pinch to zoom, and press **F** to reset. Turn on automatic rotation with the spin button or the space bar.
- Switch between Texture, Clay and Wire. Try Unlit to see baked colors without the studio lighting. Click the map thumbnail to inspect the UV layout. The camera button saves a PNG of the current view.
- Choose **Open GLB** or drop the exported GLB onto the viewport to inspect full geometry. This uses more memory. The viewer is designed for single-mesh 3D Studio GLBs under 320 MB. The map download corresponds to the loaded display model. Use **BaseColor.png** for the full map.

## GPU profiles

**Auto** measures the Invoke execution GPU, asks Invoke to release idle cached models and checks free memory again. It uses the highest tier that passes both checks. The Low VRAM template explicitly selects Low VRAM. Other generation templates start on Auto. Profiles govern memory, token counts and placement. They leave the selected engine, refinement grid, steps and texture size intact.

| Profile | Typical card | Auto minimum total / free (MiB) | Direct3D token budget | Automatic base grid limit | WTiVo |
| --- | --- | --- | --- | --- | --- |
| Low VRAM | 6–8 GB | fallback | 80,000 | 1024 | CPU, up to 1024 |
| Balanced | 10–12 GB | 9,600 / 8,064 | 150,000 or 160,000 with four views | 1024 | CUDA, up to 1024 |
| Full Quality | 16 GB | 15,360 / 12,800 | 200,000 | 1536 | CUDA, up to 1536 |
| Maximum Detail | 24 GB+ | 23,040 / 19,456 | 300,000 | 1536 | CUDA, up to 1536 |

These are scheduling targets. The tested GPU is an 8 GB RTX 4060. Higher profiles were checked with simulated memory readings. A fallback cannot supply missing VRAM. Auto defaults to Low VRAM when detection fails. A manual profile above a measured limit reports the available memory. Use **configure.py --gpu** for a snapshot. Actual selections appear in progress messages, **Settings.json** and gallery metadata.

## Mesh and memory

- **Background** in Auto preserves a cutout or runs BiRefNet. **Use alpha** requires transparency. Remove forces segmentation.
- **Refinement** offers Base mesh only, 512 Draft, 1024 Standard and 1536 Fine. The first option skips Direct3D for the selected engine. Auto base generation targets 512 for VecShape, up to 1024 for TRELLIS.2 and up to 1536 for Pixal3D. A lower refinement grid also limits the automatic base. Dense shapes can be scaled down within the grid to stay under the token budget.
- **Staged** follows the 15-step LCM and CFG schedule from workflows 01 and 05. Auto uses a complete set of original BF16 checkpoints on Full Quality or higher when available. Otherwise it uses INT8. GPU computation uses FP16. View weights use mesh normals. Results can differ from the original graphs. **Efficient** runs standalone FDG refinement. For the optional Max detail branch, use Efficient with 20 steps per level and keep the raw GLB.
- **Watertight · WTiVo** replaces the CPU solid cleanup pass. The plugin audits the reduced geometry for open edges, orientation, nonmanifold edges and collapsed faces before creating any UV seams. See **Settings.json → topology**. Passing this check can still leave separate pieces or self-intersections. Check a print in a slicer.
- **Clean mesh** uses CPU solid reconstruction. It can close intentional openings or soften small features. **Keep raw GLB** saves a second, dense unpainted copy before cleanup. **Target triangles** is an approximate upper target after cleanup. Zero skips reduction. **Sharp edges** enables dual contouring during refinement.
- GPU stages release their workers on exit. UltraTex streams quantized weights under a 5.25 GiB PyTorch allocation limit on Low VRAM. Higher tiers cache some decoded projections on the GPU. CPU workers handle UVs, baking, simplification and previews. Other apps, the display and driver consume memory too. Leave room for temporary files and system RAM. The first run may compile kernels. Use Invoke’s queue cancellation to stop a job.

## Files and recovery

The asset folder contains the named GLB, **Preview.png**, **Settings.json**, **Gallery.json**, and the enabled **BaseColor.png**, **Viewer.html** and raw GLB outputs. Settings records all options, stage times and warnings. If a texture worker fails after a new mesh is complete, the gallery keeps the clay result. Retry with Retexture. For a missing dependency, run the setup check or choose Reference or Off. Find logs under **outputs/3DStudio/_logs**.

See the [setup and recovery guide](docs/STANDALONE.md), [build and test instructions](docs/BUILD.md), [change log](CHANGELOG.md), [credits](CREDITS.md), [third-party terms](docs/THIRD_PARTY.md) and [GPL-3.0-only license](LICENSE).
