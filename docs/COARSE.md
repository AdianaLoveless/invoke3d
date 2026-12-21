# TRELLIS.2 and Pixal3D base meshes

Choose **TRELLIS.2** for a single image. Choose **Pixal3D** when the same object is visible from four angles. In either case, use a clean silhouette and keep the entire object in frame. The base mesh can go directly to mesh cleanup or into Direct3D for refinement.

For Pixal3D, use **front, left, back, right** in that order. The left camera sees a character looking toward the left edge of its picture. The right camera sees it looking toward the right edge. Match the pose and scale across the views. A strip goes left to right. A 2×2 sheet goes across the first row, then across the second.

The **base resolution** sets the initial shape grid. A 512 base skips the second shape pass and uses the least memory. The 1024 and 1536 grids use the 512 result to locate the higher-resolution surface. You can still ask Direct3D to refine a 512 base at a larger resolution. The number of occupied cells varies with the object, so a spiky or layered character may take substantially longer than a compact one at the same setting.

With automatic base resolution, a memory limit triggers a retry at the next smaller base grid. The chosen Direct3D grid stays the same. An explicit base resolution is honored, so a memory error at that setting calls for a smaller base or more free GPU memory.

## Local components

The worker reads three files from the configured asset root. Choose the model for the active engine and both shared files. For interpreter and driver setup see [Setup](SETUP.md).

| Component | File under the asset root |
| --- | --- |
| TRELLIS.2 | `models/diffusion_models/trellis_2_int8_convrot.safetensors` |
| Pixal3D | `models/diffusion_models/pixal3d_multiview_int8_convrot.safetensors` |
| Image features and NAF | `models/clip_vision/dino_v3_L_naf_fp32.safetensors` |
| Structure and shape decoder | `models/vae/trellis_2_shape_vae_bf16.safetensors` |

The isolated Python worker uses PyTorch with CUDA, safetensors, Pillow, NumPy and SciPy. It runs directly from the installed weights, removes the asset application's package path from Python, and makes no network requests. It does not launch or import ComfyUI. Each job owns its CUDA context and releases it when the worker exits.

## How the worker maps the workflow

| Stage | TRELLIS.2 | Pixal3D |
| --- | --- | --- |
| Reference | PixelArtistry low-memory preset | PixelArtistry four-view preset |
| Structure | 20 steps | 30 steps |
| Initial shape | 15 steps | 20 steps |
| Higher resolution, when selected | 15 steps | 12 steps |
| Projection | Global DINOv3 image tokens | Four cameras at 20° field of view with averaged global and projected features |

The original presets use structure seed 56 and shape seed 42. Invoke derives the structure seed from the selected shape seed. The first two Euler stages use the normal schedule, followed by the simple schedule for the higher-resolution pass. Guidance starts at 7.5, then switches to 1 near the end. The worker computes the conditional and unconditional predictions sequentially. Different devices and arithmetic modes can produce slightly different samples from the same seed.

The worker loads one flow at a time. With sufficient free memory it converts just that flow from INT8 ConvRot to BF16 for faster sampling. Under tighter memory limits it keeps the INT8 weights and rotates activations in small batches. The decoder materializes only active children of each sparse neighborhood. It estimates the working space before expanding a potentially large layer and reports `COARSE_LIMIT` if the selected grid would exceed the available budget.

The exported NumPy archive contains float32 `vertices` and int32 `faces` in glTF coordinates, with Y up and the front along positive Z. TRELLIS.2 requires a rotation from its Z-up training frame. Pixal3D already uses the output frame.

The model predicts unsigned surface intersections. Fixed triangle orders would bias the normals used to weight the four refinement cameras. A temporary voxel volume estimates the exterior, then nearby triangles vote on their shared edge direction. This changes winding without moving vertices. Open surfaces, overlapping layers and separate pieces can still occur. Use solid cleanup for a smoother printable candidate and check the finished model before printing.

## Verification and source notes

Run `python -s -B tests/coarse_test.py -v` in the node pack with the worker interpreter. The offline tests cover camera order, mask preparation, ConvRot, flow schedules, neighborhood filtering, sparse convolution, tiled subdivision, coordinate snapping, outward winding and the mesh archive. They require no checkpoints or GPU.

The 1.2 checks ran both engines at 512 and 1024 on an RTX 4060 with 8 GB. In one 1024 TRELLIS.2 test, the model sampled 22,122 shape tokens and produced 8.84 million vertices and 17.66 million triangles in 340 seconds. Peak PyTorch memory was 3.29 GiB allocated and 3.59 GiB reserved. The final sparse decoder took 9.4 seconds at 2.36 GiB allocated.

A four-view Pixal3D test on the same card used an explicit 1536 base grid with the Low VRAM profile. It sampled 19,821 shape tokens, produced 7.41 million vertices and 15.37 million triangles in 253 seconds and peaked at 3.43 GiB allocated and 3.88 GiB reserved. The archive passed vertex and index checks and the CPU renderer displayed all three angles. Auto still caps the base at 1024 for that profile because a denser object can exceed the available space. The 1536 TRELLIS.2 base is unverified.

These are separate base-mesh runs. Times exclude Direct3D, solid cleanup and texturing. See the [other measured stages](BUILD.md#what-was-measured-in-12).

The model conventions were adapted from [ComfyUI's TRELLIS.2 model and VAE](https://github.com/Comfy-Org/ComfyUI/tree/main/comfy/ldm/trellis2), [conditioning and camera code](https://github.com/Comfy-Org/ComfyUI/blob/main/comfy_extras/nodes_trellis2.py) and [image encoders](https://github.com/Comfy-Org/ComfyUI/tree/main/comfy/image_encoders). The standalone implementation uses the regular Hadamard transform used by [Comfy Kitchen](https://github.com/Comfy-Org/comfy-kitchen) for the installed ConvRot checkpoints. The neighborhood filter follows [Valeo AI's NAF](https://github.com/valeoai/NAF). The [pack license](../LICENSE) covers the integration code. Each model and input asset remains subject to its own terms. See [Credits](../CREDITS.md).
