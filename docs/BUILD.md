# Build and verification

## Windows x64 CPU extensions

The three prebuilt DLLs in **workers** run as part of separate workers. Review their code before installing. To build local replacements use Visual Studio Build Tools with the MSVC x64 C++ toolchain and Windows SDK. Start in a separate working clone and stop active 3D jobs first. The commands write DLLs into the clone. Temporary compiler files go to the Windows temp directory. WTiVo uses its own external binaries.

~~~powershell
.\workers\mesh_build.cmd
.\workers\texture_build.cmd
.\workers\proxy_build.cmd
~~~

The first two compile the adjacent C++ and header sources. The third builds the attribute-aware simplifier from the included meshoptimizer 1.0 source under its [MIT terms](../workers/meshoptimizer/LICENSE.md). No CUDA toolkit is required to build these three extensions. The external Direct3D worker has its own separate CUDA requirements.

## Tested environment

These versions describe a working installation. Avoid installing them into Invoke's environment. The two Python environments must stay separate.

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

## Run tests

From the repository root, substitute your Invoke and asset locations. The integration checks expect a configured pack with the external dependencies in place. The first two tests only need the Invoke interpreter. The Node Manager test needs a committed local Git checkout named **invoke3d**. It uses an isolated temporary database, checks the imported workflow authors and removes only its own disposable clone. On Windows it clears the read-only flag on the test clone's private Git pack files before removal. See the [removal note](SETUP.md#troubleshooting-and-removal). No Git hosting service is contacted.

~~~powershell
$invoke = 'INVOKE_ROOT\.venv\Scripts\python.exe'
$assets = 'PORTABLE_FOLDER\ComfyUI'
$portable = Join-Path (Split-Path $assets) 'python_embeded\python.exe'
$direct = Join-Path $assets 'custom_nodes\ComfyUI-Direct3D-V3-1.1-comfyui_nodes\.runtime\Scripts\python.exe'
& $invoke -I -B -X utf8 .\tests\setup_test.py
& $invoke -I -B -X utf8 .\tests\studio_test.py
& $invoke -I -B -X utf8 .\tests\pipeline_test.py
& $invoke -I -B -X utf8 .\tests\routing_test.py
& $invoke -I -B -X utf8 .\tests\profiles_test.py
& $invoke -I -B -X utf8 .\tests\multiview_test.py
& $invoke -I -B -X utf8 .\tests\clay_test.py
& $portable -s -B -X utf8 .\tests\coarse_test.py
& $portable -s -B -X utf8 .\tests\watertight_test.py --root $assets
& $portable -s -B -X utf8 .\tests\watertight_audit_test.py
& $portable -s -B -X utf8 .\workers\mesh_test.py
& $portable -s -B -X utf8 .\workers\texture_test.py
& $portable -s -B -X utf8 .\workers\vecshape_test.py $assets
& $portable -s -B -X utf8 .\tests\proxy_test.py
& $direct -I -B -X utf8 .\workers\refine_test.py $assets
& $direct -I -B -X utf8 .\tests\ultra_preflight_test.py $assets
& $direct -I -B -X utf8 .\tests\ultra_layout_test.py $assets
& $invoke -I -B -X utf8 .\tests\manager_test.py
~~~

The tests include simulated VRAM conditions, four-camera routing, API validation, real CPU WTiVo repair and GLB edge checks. They do not benchmark every GPU. Run **examples/build_workflows.py** to regenerate the eight JSON templates after changing their definitions. See the [coarse worker notes](COARSE.md) for dependencies and numerical checks.

## Try the offline viewer

Run the following with portable Python. Open **examples/Trefoil.html** in a WebGL 2 browser. Click **3D Studio** to open credits. Test camera position, orbit, zoom, lighting, the texture inspector, wireframe and PNG export. Open **examples/Trefoil.glb** to test local file handling. This demonstration does not start Invoke or use AI inference.

~~~powershell
& $portable -s -B -X utf8 .\examples\make_demo.py
~~~

To report a problem, include the pack version, Invoke version, GPU and selected controls. Give the failed stage and a short excerpt of the log. Remove file paths, private prompts, user IDs and any tokens before sharing.
