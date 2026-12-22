"""Private environment probe. Exercise the same Windows Triton JIT as refinement."""
import importlib.util
import sys

for package in ("comfy", "comfy_api", "folder_paths"):
    if importlib.util.find_spec(package) is not None:
        raise RuntimeError(f"Unexpected host package in private worker: {package}")
import torch
import torchvision

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable. Check your NVIDIA driver and Windows x64 Python installation.")
if torch.__version__ != '2.8.0+cu128' or torchvision.__version__ != '0.23.0+cu128':
    raise RuntimeError("Worker CUDA packages differ from the tested versions. Re-run Install.cmd.")
print("CUDA ready:", torch.cuda.get_device_name(0), torch.__version__, flush=True)

if "--triton" in sys.argv:
    print("Testing the Triton GPU compiler...", flush=True)
    import triton
    import triton.language as tl

    @triton.jit
    def check_add(x, y):
        offsets = tl.arange(0, 32)
        tl.store(y + offsets, tl.load(x + offsets) + 1.0)

    a = torch.arange(32, dtype=torch.float32, device="cuda")
    b = torch.empty_like(a)
    check_add[(1,)](a, b)
    if not torch.equal(b, a + 1):
        raise RuntimeError("The CUDA compiler test returned incorrect values.")
    print("Triton compiler passed.")
