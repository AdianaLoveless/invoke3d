# Build and verification

## Standalone verification

The Windows standalone preview ran on InvokeAI 7.0.1, an RTX 4060 with 8 GB VRAM and 32 GB system RAM. Setup created separate Python 3.12 worker environments, loaded CUDA libraries and ran a Triton kernel. An existing portable installation remained on disk. Neither private environment had ComfyUI installed.

A separate Invoke data directory imported ten workflows. A real queue job generated **Cinderback** from one 2048 × 2048 image made in Invoke with [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo). The table records the settings for that run. The packaged Direct3D template starts at 1024, so select 512 for this comparison.

| Stage | Settings |
| --- | --- |
| Input | Single color image, Auto background with BiRefNet, no clay guide |
| GPU | Auto selected Low VRAM with the 6 GB refinement budget |
| Shape | VecShape, automatic base grid of 512, 50 steps, seed 42 |
| Refinement | Direct3D-V3 1.1 with Meta DINOv3, Efficient, INT8, grid 512, 8 steps, seed 2026 |
| Cleanup | Clean mesh on, Sharp edges and WTiVo off, 200,000 triangles |
| Paint | Reference on CPU, 1024 × 1024 map |

![Unpainted Cinderback mesh from three angles](cinderback-clay.png)

![The same mesh after CPU reference painting](cinderback-texture.png)

The workers took about 6 minutes 9 seconds in total, excluding setup and queue delays. The rear of the shell shows how single-view projection softens hidden details. The job saved a GLB and offline viewer. The test intercepted the browser launch.

The Direct3D preview used SHA-256-verified local model copies. The beta also exercised the optional features in separately installed private workers with verified local weights and transparent test inputs. Each row describes a pipeline test on the same PC. These tests bypassed the Invoke UI.

| Beta test | Result |
| --- | --- |
| Pixal3D with four references | Produced a 1,756,444-triangle base mesh using the Low VRAM profile |
| WTiVo on the Pixal3D mesh | CPU repair at 512 and reduction to 60,000 triangles. The GLB audit found zero open, nonmanifold or misoriented edges and zero degenerate faces |
| TRELLIS.2 with one reference | Exported 60,000 triangles without WTiVo. The edge audit passed for this example |
| UltraTex Draft on the repaired mesh | Six 512-pixel views, two steps and a 1024 × 1024 embedded texture. The mesh retained 60,000 triangles |

Different subjects can leave gaps or introduce disconnected parts. Test your own meshes before printing. Higher resolutions, BF16 refinement, GPU WTiVo, maximum-quality texturing, all optional downloads from scratch and a second PC remain outside this beta verification. See [setup](STANDALONE.md) and [model terms](THIRD_PARTY.md).

## Windows x64 CPU extensions

The three prebuilt DLLs in **workers** run as part of separate workers. Review their code before installing. To build local replacements use Visual Studio Build Tools with the MSVC x64 C++ toolchain and Windows SDK. Start in a separate working clone and stop active 3D jobs first. The commands write DLLs into the clone. Temporary compiler files go to the Windows temp directory. WTiVo uses its own external binaries.

~~~powershell
.\workers\mesh_build.cmd
.\workers\texture_build.cmd
.\workers\proxy_build.cmd
~~~

The first two compile the adjacent C++ and header sources. The third builds the attribute-aware simplifier from the included meshoptimizer 1.0 source under its [MIT terms](../workers/meshoptimizer/LICENSE.md). No CUDA toolkit is required to build these three extensions. The external Direct3D worker has its own separate CUDA requirements.

## Earlier portable environment

These versions describe the earlier portable tests below. For standalone dependencies see [primary worker](../installer/extras.py) and [refinement worker](../installer/refiner.py). Keep worker packages out of Invoke's Python environment.

| Component | Observed setup |
| --- | --- |
| Host | InvokeAI 7.0.1 on Windows x64 |
| GPU | GeForce RTX 4060, 8 GB |
| Portable Python | 3.12.10, torch 2.8.0+cu128, torchvision 0.23.0+cu128, transformers 5.27.1 |
| Portable image and mesh stack | numpy 2.5.5, scipy 1.18.1, pillow 13.0.0, scikit-image 0.26.0, safetensors 0.8.0 |
| Portable texture dependencies | gguf 0.19.0, moderngl 5.13.0, glcontext 3.3.0, einops 0.8.2, trimesh 5.2.5, threadpoolctl 3.8.0 |
| Direct3D private Python | 3.12.10, torch 2.8.0+cu128, torchvision 0.23.0+cu128, triton-windows 3.8.0.post28, transformers 4.57.6 |
| Texture library | UltraTex Modular 2.3.16rc1 as reported by pyproject.toml |

The texture workers use the private interpreter for Triton and also look for GGUF and camera libraries in the portable interpreter's site-packages. See [Setup](SETUP.md) for directories.

## Earlier portable measurements

These are separate local checks on the 8 GB RTX 4060. Each time covers the listed stages only. Inputs, occupied voxels, concurrent applications and compiled kernel caches all affect performance.

| Check | Settings | Result |
| --- | --- | --- |
| Invoke queue, four-view sheet | Auto chose Low VRAM. Pixal3D and eight-step Direct3D at 512, CPU WTiVo, one million triangles, saved raw mesh and viewer | 270 seconds of worker time. The final edge audit found zero bad edges and zero collapsed triangles. |
| Staged single and four-view refinement | 512, 15 LCM steps, INT8 checkpoints, FP16 compute | 68 and 242 seconds respectively. |
| Staged single-view cascade | Two steps each at 512, 1024 and 1536 | 134 seconds, 7.91 million raw triangles, 2,602 MiB peak PyTorch allocation. This abbreviated test checks the stage transitions. |
| Ten-view UltraTex repaint | Separate one-million-triangle WTiVo model, 1024 × 1024 images, three-step setting, 2048 × 2048 base color | 201 seconds including the display proxy. The resulting GLB retained one million triangles. |

The 1536 cascade and ten-view checks used shorter sampling schedules than the corresponding templates. A PyTorch allocation figure excludes other programs and GPU driver usage. The 10–12, 16 and 24+ GB profile choices were tested with simulated memory readings. The original BF16 Direct3D set and a complete Qwen Image 2.1 editor were unavailable for end-to-end verification. The CPU relief path and the Qwen VAE were tested separately.

## Run tests

Start in the repository root with Python 3.12 on PATH. If needed, replace **python** with the full path to your interpreter.

~~~powershell
python -I -B -X utf8 .\tests\installer_test.py
python -I -B -X utf8 .\tests\installer_models_test.py
python -I -B -X utf8 .\tests\installer_refiner_test.py
python -I -B -X utf8 .\tests\installer_extras_test.py
~~~

For integration checks, substitute your Invoke and library locations. The full set expects a configured Full installation. If using an isolated configuration, set **INVOKE3D_CONFIG** to its absolute JSON path in this shell. The Node Manager test needs a committed local Git checkout named **invoke3d**. It uses an isolated temporary database, checks the imported workflow authors and removes only its own disposable clone. On Windows it clears the read-only flag on the test clone's private Git pack files before removal. See the [removal note](SETUP.md#troubleshooting-and-removal). No Git hosting service is contacted.

~~~powershell
$invoke = 'INVOKE_ROOT\.venv\Scripts\python.exe'
$library = 'D:\Studio3D'
$assets = Join-Path $library 'assets'
$worker = Join-Path $library 'runtime\Scripts\python.exe'
$direct = Join-Path $assets 'custom_nodes\ComfyUI-Direct3D-V3-1.1-comfyui_nodes\.runtime\Scripts\python.exe'
& $invoke -I -B -X utf8 .\tests\setup_test.py
& $invoke -I -B -X utf8 .\tests\studio_test.py
& $invoke -I -B -X utf8 .\tests\pipeline_test.py
& $invoke -I -B -X utf8 .\tests\routing_test.py
& $invoke -I -B -X utf8 .\tests\profiles_test.py
& $invoke -I -B -X utf8 .\tests\multiview_test.py
& $invoke -I -B -X utf8 .\tests\clay_test.py
& $worker -s -B -X utf8 .\tests\coarse_test.py
& $worker -s -B -X utf8 .\tests\watertight_test.py --root $assets
& $worker -s -B -X utf8 .\tests\watertight_audit_test.py
& $worker -s -B -X utf8 .\workers\mesh_test.py
& $worker -s -B -X utf8 .\workers\texture_test.py
& $worker -s -B -X utf8 .\workers\vecshape_test.py $assets
& $worker -s -B -X utf8 .\tests\proxy_test.py
& $direct -I -B -X utf8 .\workers\refine_test.py $assets
& $direct -I -B -X utf8 .\tests\ultra_preflight_test.py $assets
& $direct -I -B -X utf8 .\tests\ultra_layout_test.py $assets
& $invoke -I -B -X utf8 .\tests\manager_test.py
~~~

The tests include simulated VRAM conditions, four-camera routing, API validation, real CPU WTiVo repair and GLB edge checks. They do not benchmark every GPU. Run **examples/build_workflows.py** to regenerate the ten JSON templates after changing their definitions. See the [coarse worker notes](COARSE.md) for dependencies and numerical checks.

## Try the offline viewer

Use the primary worker defined above. Open **examples/Trefoil.html** in a WebGL 2 browser. Click **3D Studio** to open credits. Test camera position, orbit, zoom, lighting, the texture inspector, wireframe and PNG export. Open **examples/Trefoil.glb** to test local file handling. This demonstration does not start Invoke or use AI inference.

~~~powershell
& $worker -s -B -X utf8 .\examples\make_demo.py
~~~

To report a problem, include the pack version, Invoke version, GPU and selected controls. Give the failed stage and a short excerpt of the log. Remove file paths, private prompts, user IDs and any tokens before sharing.
