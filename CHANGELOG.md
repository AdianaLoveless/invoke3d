# Changes

## 1.2.0

Private release candidate by **@AdianaLoveless**.

- Added automatic GPU detection with four memory profiles, warmed weight caches for higher-memory UltraTex runs and selective retries after GPU allocation failures.
- Added the Grey Clay Image, Full Quality, Pixal3D MultiView, Watertight + Texture and Native Single or MultiView workflows. Retained the Low VRAM, Retexture and Open Viewer workflows.
- Ported single-view TRELLIS.2 and four-view Pixal3D into independent workers. Added strip, 2 × 2 and separate-image inputs. All four cameras guide both the base and the refinement pass.
- Added staged LCM with CFG, Surface Nets and optional BF16 checkpoints to the Direct3D 1.1 worker. Kept the INT8 FDG route available.
- Added CPU and GPU WTiVo paths with a reduced-mesh edge audit. Preserved original dense exports before cleanup.
- Added CPU relief and optional local Qwen Image 2.1 for preparing a clay reference. Added focused component checks and a separate Qwen model folder setting.
- Preserved 1.1 node identifiers, per-user settings and prior gallery links. Reimport the updated templates to get the new form fields.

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
