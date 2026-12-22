# Standalone installation on Windows

3D Studio for Invoke by [@AdianaLoveless](https://github.com/AdianaLoveless) runs image-to-mesh jobs through Invoke's queue. The installer creates private Python environments and retrieves selected upstream libraries and model files. ComfyUI is unnecessary. Some library folders retain their upstream project names for compatibility.

## First installation

1. Start InvokeAI 7 once to create its data folder, then close it. Find the folder containing **invokeai.yaml**. Check for a previous copy of **nodes/invoke3d** before continuing.
2. Extract the complete distribution ZIP. Run **invoke3d/Install.cmd**. For a new installation, enter the Invoke data folder when asked. Setup will copy the packaged files to **nodes/invoke3d** after the worker checks. If using a source checkout, place **invoke3d** in **nodes** yourself and run **Install.cmd** there.
3. Choose a profile and a dedicated, empty library directory on a drive with enough space, such as **D:\Studio3D**. Use a short local path outside **nodes**. The default is **%LOCALAPPDATA%\Invoke3DStudio\Library**. Leave the model import prompt empty to download public files. For Direct3D, follow the Meta instructions below.
4. Read the plan and [third-party terms](THIRD_PARTY.md). Approving it downloads third-party code, native extensions and model data. Setup can take a while on the first run. It checks CUDA, imports and model hashes before saving settings.
5. Start Invoke. Select **Workflow → … → Import from JSON**. Open the file in **nodes/invoke3d/workflows** shown in the table. Choose one complete, clearly framed subject. Click **Invoke**. The gallery preview links back to files under **outputs/3DStudio**.

Use Windows x64 with an NVIDIA GPU, an up-to-date CUDA 12.8 capable driver, and 64-bit CPython 3.12 with venv, pip, headers and libraries. The launcher can use Invoke's compatible **.venv** for bootstrapping when run inside **nodes**. It also looks for the Windows Python launcher and Python on PATH. If neither works, install Python 3.12 x64 from [python.org](https://www.python.org/downloads/windows/). Keep the base Python installation in place. No pip packages are installed into Invoke. The development machine has an RTX 4060 with 8 GB of VRAM and 32 GB RAM. Allow additional storage for generated models, caches and temporary files.

## Pick a profile

| Menu choice | Features | Model data | Suggested free space | First workflow |
| --- | --- | ---: | ---: | --- |
| 1 · Starter | VecShape INT8, BiRefNet, CPU clay, reference painting, GLB and viewer | 6.17 GiB | 22 GiB | 3D Studio - Starter.json |
| 2 · Direct3D | Starter plus 512, 1024 and 1536 INT8 refinement | 14.09 GiB | 38 GiB | 3D Studio - Direct3D.json |
| 3 · Standard | Direct3D plus UltraTex neural textures | 26.44 GiB | 51 GiB | 3D Studio - Low VRAM.json |
| 4 · Full | Standard plus TRELLIS.2, Pixal3D multi-view and WTiVo | 38.68 GiB | 65 GiB | 3D Studio - Full Quality.json |

The menu controls installed features. The **GPU profile** control inside Invoke separately sets the working memory budget. Starter and Direct3D use **Reference** painting. Set **Retexture** to **Reference** on either of those installations. Review the non-commercial restrictions on the FLUX.2 Klein base 9B weights before selecting Standard or Full. The optional legacy Qwen Image 2.1 clay tool needs a separate host installation. Standalone uses **CPU relief** for **Auto**. UltraTex's Qwen3 text encoder is a separate component.

## Direct3D encoder access

Starter requires no gated files. For options 2 through 4, request access to [Meta DINOv3 ViT-H/16+](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m). Once approved, open [the pinned revision](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m/tree/c807c9eeea853df70aec4069e6f56b28ddc82acc) while signed in. Download **config.json**, **preprocessor_config.json** and **model.safetensors** into the same folder. Use the actual model file, about 3.13 GiB. Choose that folder at the import prompt or place these files in **Library\import** under the chosen library. Keep your account token out of the installer. Setup checks integrity before using the files.

Existing weights can also be imported from a matching **assets** or **models** tree. Setup copies only matching model files into the library and verifies their SHA-256 hashes. Source paths are read-only. The library can run independently after import. The manifest in [models.py](../installer/models.py) lists the exact sizes, revisions, paths and checksums.

## Command line

From the **invoke3d** folder in PowerShell, preview the plan or check a library. A plan makes no changes. A check reads model files, loads the worker libraries and runs CUDA tests. Checks may populate compiler caches.

~~~powershell
.\Install.cmd --plan --profile base --home "D:\Studio3D"
.\Install.cmd --install --profile geometry --source "D:\Downloads\image_encoder" --home "D:\Studio3D"
.\Install.cmd --check --profile geometry --home "D:\Studio3D"
~~~

Run from an extracted ZIP with **--invoke-root "D:\InvokeAI"** to install the pack alongside a new library. Omit this flag to manage dependencies for a pack already in **nodes**. Add **--wtivo** for watertight cleanup or **--bf16** to add 8.50 GiB of refinement weights to a Direct3D profile. Repeat **--source** for separate import directories. **--yes** accepts the displayed installation plan. **--config** selects a private JSON file for a test installation. Set **INVOKE3D_CONFIG** to the same absolute path before starting that Invoke instance.

## Troubleshooting

| Symptom | Next step |
| --- | --- |
| Setup cannot find Invoke | Select the data directory containing **invokeai.yaml**. Start Invoke once if it has never run. |
| Setup reports a missing ZIP manifest | Extract the Windows release asset in full. GitHub's automatic source archives use the checkout instructions above. |
| Python is missing | Install 64-bit CPython 3.12 with the launcher and pip. Check with **py -3.12 --version**. |
| A public model download stalls | Large Hugging Face files use the private worker's Hub client. On client failure setup tries direct HTTPS. A stopped Hub download may start over. Direct transfers can reuse a partial file. Check your disk space and retry using the same library. |
| Hugging Face warns about unauthenticated requests | Expected for public downloads. Setup uses anonymous access. Leave account tokens out of the installer and logs. |
| The Direct3D encoder is missing | Check the exact revision and all three Meta files above, or select Starter. |
| CUDA runs out of memory | Close other GPU jobs. Choose Low VRAM, Reference painting and the Starter template. Add refinement at 512 only after that succeeds. |
| No model appears in the viewer | Keep **Viewer.html** alongside the exported files. Try a WebGL 2 browser with hardware acceleration enabled. Use the viewer's file control to open the GLB. |

For a bug report, include the profile, Windows and Invoke versions, GPU and VRAM, workflow and the first failure. Remove usernames, paths, private images, signed URLs and tokens. To verify the downloaded ZIP before extraction, compare the output of **Get-FileHash .\invoke3d-v1.2.0-beta.1-windows-x64.zip -Algorithm SHA256** with the separate **.sha256** asset.

## Recovery, upgrades and removal

- Rerun setup with the same library path to retry or add features. Stop active 3D jobs first. Valid model files and pinned downloads are reused. Interrupted transfers can resume when the host supports range requests. If a model fails verification, move the reported file aside and retry.
- The upstream ZIPs and CUDA wheels have pinned SHA-256 hashes. Other Python packages are installed as binary wheels from PyPI. The installer pins direct dependencies. Their transitive dependencies are resolved by pip. Setup needs HTTPS access to PyPI, PyTorch, GitHub, Hugging Face and, for UltraTex, ModelScope. A model generation job runs locally.
- For a Triton failure, check the NVIDIA driver, Python headers and libraries, available disk space, path length and whether the bundled compiler can start. The installer tests a small GPU kernel before enabling refinement. For WTiVo extraction issues, follow the 7-Zip instructions printed by setup.
- By default the selected library is recorded in **%LOCALAPPDATA%\Invoke3DStudio\studio.json**. A successful switch backs up an existing settings file alongside it. To revert, close Invoke and restore the previous settings file and corresponding plugin folder. A failed dependency check preserves existing settings.
- To replace an older plugin, close Invoke and move **nodes/invoke3d** to a backup outside **nodes** before installing the ZIP. To keep using an existing portable asset collection, follow [legacy setup](SETUP.md).
- To uninstall, close Invoke and remove only this pack from **nodes**. Keep your generated models. The worker library is separate and may be shared between installations. Remove it only when you no longer need those downloads.
