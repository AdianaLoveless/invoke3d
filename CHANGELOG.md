# Changes

## v1.2.0-beta.1

Windows x64 beta by **[@AdianaLoveless](https://github.com/AdianaLoveless)**. Invoke's node and workflow versions remain **1.2.0**.

Start with **[Standalone setup](docs/STANDALONE.md)**. See [tested settings and limits](docs/BUILD.md#standalone-verification) and [third-party terms](docs/THIRD_PARTY.md) before adding optional components.

- Added [standalone setup](docs/STANDALONE.md), isolated worker environments, verified model downloads, local weight imports, a GPU compiler test and the Starter and Direct3D workflows. No ComfyUI installation is required. The portable configuration remains available.
- Added automatic GPU detection with four memory profiles, warmed weight caches for higher-memory UltraTex runs and selective retries after GPU allocation failures.
- Added the Grey Clay Image, Full Quality, Pixal3D MultiView, Watertight + Texture and Native Single or MultiView workflows. Retained the Low VRAM, Retexture and Open Viewer workflows.
- Ported single-view TRELLIS.2 and four-view Pixal3D into independent workers. Added strip, 2 × 2 and separate-image inputs. All four cameras guide both the base and the refinement pass.
- Added staged LCM with CFG, Surface Nets and optional BF16 checkpoints to the Direct3D 1.1 worker. Kept the INT8 FDG route available.
- Added CPU and GPU WTiVo paths with a reduced-mesh edge audit. Preserved original dense exports before cleanup.
- Added CPU relief for preparing a clay reference. Existing portable installations can also configure the optional Qwen Image 2.1 editor.
- Preserved 1.1 node identifiers, per-user settings and prior gallery links. Reimport the updated templates to get the new form fields.

The [standalone queue test](docs/BUILD.md#standalone-verification) used verified local copies of large weights. A fresh download of every model and full standalone runs of the optional engines and neural painting remain unverified. Read the [third-party terms](docs/THIRD_PARTY.md) before choosing a profile.

## 1.1.1

First community release candidate by **@AdianaLoveless**.

- Replaced machine-specific paths with a configuration assistant, per-user settings and explicit offline checks.
- Added author information to all three workflow templates, the viewer's About panel, software metadata, documentation and citation file.
- Included source for all three Windows CPU extensions, tests and an original procedural viewer demo.
- Preserved invocation IDs and the option to read the previous private configuration.

## 1.1.0

Local development build. Introduced CPU reference painting, UltraTex six-view and ten-view painting, reuse of saved geometry and an offline interactive WebGL viewer.

## 1.0.0

Local development build. Added a low-memory VecShape and Direct3D V3 1.1 pipeline, CPU cleanup, GLB export and Invoke gallery previews.
