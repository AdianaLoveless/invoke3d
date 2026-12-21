# 3D Studio for Invoke

**By [@AdianaLoveless](https://github.com/AdianaLoveless)** · 1.1.1 · Community node pack for InvokeAI 7 · Windows x64 / NVIDIA

Turn a single image into a 3D model, repaint a saved mesh, or open an offline interactive viewer from an Invoke workflow. The exported GLB can carry its own base-color map. ComfyUI can stay closed.

![3D Studio displaying a teal ceramic trefoil with gold and ivory inlay](docs/viewer.png)

*The screenshot shows an original procedural viewer demo. It illustrates the controls and material display. The generator is in [examples](examples/make_demo.py).*

## Before installing

This release is for Windows users with the **external model files and compatible Python runtimes** described in [Setup](docs/SETUP.md). It reuses libraries in a portable ComfyUI-style installation. The pack does not start a ComfyUI server, install Python packages into Invoke or download weights. Check [model terms](CREDITS.md) before use. The optional UltraTex route uses a FLUX.2 Klein base 9B checkpoint under a non-commercial license.

1. **Recommended on Windows** — use the packaged ZIP. Close Invoke. Extract the single **invoke3d** folder to Invoke's **nodes** directory. Check that **nodes/invoke3d/__init__.py** exists. Avoid a second copy with the same invocation IDs. Review the code and bundled native extensions before installation. See [rebuild instructions](docs/BUILD.md).
2. Open the new **invoke3d** directory inside the Nodes directory shown by Invoke. Run **Configure.cmd** and choose your existing asset folder and DINOv2 Large location. Settings are private to the Windows profile. The pack loads without configured models and checks paths when a job starts.
3. Start Invoke. Use **Workflow → … → Import from JSON** to select **workflows/3D Studio - Low VRAM.json**. Choose a single subject, set **3D viewer** to **Open on this PC** if desired, and click **Invoke**. Save the original gallery item to reopen or repaint it later.

**Git option** — in Invoke, go to **Manage → Nodes → Add Nodes** and paste the Git URL below. This imports the templates automatically. Configure the installed folder as in step 2. Windows users should review the [Git removal note](docs/SETUP.md#troubleshooting-and-removal) before choosing this route.

~~~text
https://github.com/AdianaLoveless/invoke3d.git
~~~

## What to expect

Use a full, unobstructed subject against a simple background. A transparent PNG can bypass background removal. A matching grayscale reference is optional. A model built from one view can invent geometry and colors on the unseen side.

On one RTX 4060 8 GB, the six-view reference run with 1024 refinement, a 2048 map and two million triangles took about 12 minutes. Whole-card use reached 6,099 MiB in three-second samples. Actual peak memory can vary by input and system. The package includes compiled Windows x64 workers. Other platforms and smaller GPUs are untested.

## Workflows

If the templates do not appear, open **Workflow → … → Import from JSON** and choose a file below. When adding the standalone **Image to GLB** node to an existing graph, enable **Save to Gallery** and choose a texture method. The standalone node defaults to clay for compatibility.

| Workflow | What to give it | What it does |
| --- | --- | --- |
| [Low VRAM](workflows/3D%20Studio%20-%20Low%20VRAM.json) | A color image of one complete subject. A clay view at the same angle is optional. | Builds a mesh, refines it at 512 and 1024, cleans it, paints it from six views, and saves the GLB, preview and viewer. |
| [Retexture](workflows/3D%20Studio%20-%20Retexture.json) | The original three-view item from the Invoke gallery and a color reference from the same angle. | Paints another copy. Skips VecShape and Direct3D and leaves the original model in place. |
| [Open Viewer](workflows/3D%20Studio%20-%20Open%20Viewer.json) | The original three-view item from the Invoke gallery. | Opens the model on the local Invoke PC. Builds a missing viewer for a v1.0 export without rerunning model inference. |

Click **Invoke**. The gallery receives a three-view PNG. The model and files are in a new dated subfolder of **outputs/3DStudio**. Keep the original gallery item and its export folder together for the two reuse workflows. A re-uploaded PNG does not carry the original gallery association.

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

## Mesh and memory

- **Background** in Auto preserves a cutout or runs BiRefNet. **Use alpha** requires transparency. Remove forces segmentation.
- **Refinement** offers VecShape only, 512 Draft, 1024 Standard and 1536 Fine. Start at 1024 on the 8 GB RTX 4060. Fine can reduce the subject scale within its grid to stay under the 80,000-token budget. The original PixelArtistry preset uses 1536, 50 shape steps and 8 steps per level.
- **Clean mesh** uses CPU solid reconstruction. It can close intentional openings or soften small features. **Keep raw GLB** saves a second, dense unpainted copy before cleanup. **Target triangles** is an approximate upper target after cleanup. Zero skips reduction. **Sharp edges** enables dual contouring during refinement.
- GPU stages run sequentially and release their workers on exit. Direct3D uses its 6 GB preset. UltraTex uses quantized weights, streamed layers and a 5.25 GiB PyTorch allocation limit. CPU workers handle UVs, color baking, simplification and previews. Other apps, the display and driver also consume memory. Leave room for temporary files and system RAM. The first run may compile kernels. Use Invoke’s queue cancellation to stop a job.

## Files and recovery

The asset folder contains the named GLB, **Preview.png**, **Settings.json**, **Gallery.json**, and the enabled **BaseColor.png**, **Viewer.html** and raw GLB outputs. Settings records all options, stage times and warnings. If a texture worker fails after a new mesh is complete, the gallery keeps the clay result. Retry with Retexture. For a missing dependency, run the setup check or choose Reference or Off. Find logs under **outputs/3DStudio/_logs**.

See the [setup and recovery guide](docs/SETUP.md), [build and test instructions](docs/BUILD.md), [change log](CHANGELOG.md), [credits](CREDITS.md) and [GPL-3.0-only license](LICENSE).
