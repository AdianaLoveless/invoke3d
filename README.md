# 3D Studio for Invoke

**By [@AdianaLoveless](https://github.com/AdianaLoveless)** · 1.2.0 · Community node pack for InvokeAI 7 · Windows x64 / NVIDIA

Create a 3D model from one image or four matching views, paint a saved mesh, and inspect it in an offline viewer. Invoke owns the queue and gallery. The plugin reads local model files and runs one isolated worker at a time. ComfyUI can stay closed.

![3D Studio displaying a teal ceramic trefoil with gold and ivory inlay](docs/viewer.png)

*The screenshot shows an original procedural viewer demo. It illustrates the controls and material display. The generator is in [examples](examples/make_demo.py).*

## Before installing

This release is for Windows users with the **external model files and compatible Python runtimes** described in [Setup](docs/SETUP.md). It reuses libraries in a portable ComfyUI-style installation. The pack does not start a ComfyUI server, install Python packages into Invoke or download weights. Check [model terms](CREDITS.md) before use. The optional UltraTex route uses a FLUX.2 Klein base 9B checkpoint under a non-commercial license.

1. **Recommended on Windows** — use the packaged ZIP. Close Invoke. Extract the single **invoke3d** folder to Invoke's **nodes** directory. Check that **nodes/invoke3d/__init__.py** exists. Avoid a second copy with the same invocation IDs. Review the code and bundled native extensions before installation. See [rebuild instructions](docs/BUILD.md).
2. Open **invoke3d** and run **Configure.cmd**. Select **full** for all three mesh engines and WTiVo, or **standard** for the existing VecShape installation. Qwen Image 2.1 is optional. Settings stay in the Windows profile. Only the selected components are checked when a job starts.
3. Start Invoke. Use **Workflow → … → Import from JSON** to select **workflows/3D Studio - Low VRAM.json**. Choose a single subject, set **3D viewer** to **Open on this PC** if desired, and click **Invoke**. Save the original gallery item to reopen or repaint it later.

**Upgrading from 1.1** — stop Invoke. Back up the old pack outside **nodes** and install the new folder in its place. The existing per-user settings, node identifiers and gallery links still work. Reimport the new templates to see the new fields. Old personal copies keep their original form layouts. For Git installations see the [Windows removal note](docs/SETUP.md#troubleshooting-and-removal).

## What to expect

Use a full, unobstructed subject against a simple background. A transparent PNG can bypass background removal. An optional clay image guides refinement. For an accurate back or side shape, supply a turnaround. A single reference leaves unseen surfaces to the model.

On one RTX 4060 8 GB, the earlier six-view reference run with 1024 refinement, a 2048 map and two million triangles took about 12 minutes. Whole-card use reached 6,099 MiB in three-second samples. See the [1.2 test results](docs/BUILD.md#what-was-measured-in-12) for four-view generation and ten-view painting. Actual peak memory can vary by input and system. The package includes compiled Windows x64 workers. Other platforms and smaller GPUs are untested.

## Workflows

If the templates do not appear, open **Workflow → … → Import from JSON** and choose a file below. When adding the standalone **Image to GLB** node to an existing graph, enable **Save to Gallery** and choose a texture method. The standalone node defaults to clay for compatibility.

| Workflow | What to give it | What it does |
| --- | --- | --- |
| [Grey Clay Image](workflows/3D%20Studio%20-%20Grey%20Clay%20Image.json) | A color image. | Saves a same-view reference in the gallery. Choose CPU relief or Qwen Image 2.1. Use the original color image and this separate clay guide in a generation workflow. |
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

**CPU relief** preserves the original silhouette and emphasizes local luminance differences. It may retain printed patterns or shadows. **Qwen Image 2.1** uses an image editing model to reinterpret the material, which can change details. Auto picks CPU relief on Low VRAM or if Qwen is unconfigured. Explicitly selecting Qwen requires the three [optional files](docs/SETUP.md#qwen-image-21). Its external model license is for research and evaluation. The generator is independent of this helper, so a matching existing clay image also works.

## Choose a texture

| Texturing | Use it for |
| --- | --- |
| UltraTex · 6 views · 1024 | Default in both painting workflows. Six generated views and a 2048 × 2048 color map. |
| UltraTex · 10 views · 1024 | Adds four guided diagonal views after the first pass. Useful on folds, overhangs and limbs. Costs more time. |
| UltraTex · Quick · 512 | Six lower-resolution views for faster tests. Try a 1024 map. |
| Reference · CPU | Projects visible colors and estimates hidden areas from nearby colors and surface details. Thin features and the back can smear. A transparent cutout also skips GPU background removal in Auto mode. |
| Off · Clay | Skips painting and exports geometry only. Available on Image to GLB. |

**Texture size** controls the final UV map. 1024, 2048 and 4096 are supported. A larger map uses more CPU time, RAM and disk, and cannot recover details absent from the camera views. **UltraTex steps** defaults to 6. Change **Texture seed** to try a different result without changing the shape. **Match source colors** defaults to 60%. Set it to 0 to keep the generated palette.

The GLB contains UV coordinates and an embedded sRGB base-color texture. Shading uses constant roughness and metallic values. Separate normal, roughness and metallic maps are outside this build. UV seams add vertex copies. For a connected editing mesh in Blender, enable **Merge Vertices** in the glTF importer. Inspect the reverse, seams and thin features before production use.

## Inspect without running another model

**Save Viewer.html** writes a self-contained interactive preview. Double-click it in the export folder. Choose **Open on this PC** to launch a browser tab automatically after generation. Automatic launch is limited to local loopback Invoke sessions, with an administrator account in multiuser mode. You can always open the saved file yourself. **Off** skips building a viewer.

The offline viewer uses WebGL 2 in a separate browser tab. It needs no web service. The initial view targets 200,000 triangles with a map up to 1536 pixels. The final GLB keeps its full detail.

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

See the [setup and recovery guide](docs/SETUP.md), [build and test instructions](docs/BUILD.md), [change log](CHANGELOG.md), [credits](CREDITS.md) and [GPL-3.0-only license](LICENSE).
