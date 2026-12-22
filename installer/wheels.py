"""Windows x64 CUDA wheels pinned against the cu128 release index."""

WHEELS = {
    'torch-2.8.0+cu128-cp312-cp312-win_amd64.whl':'0ad925202387f4e7314302a1b4f8860fa824357f9b1466d7992bf276370ebcff',
    'torchvision-0.23.0+cu128-cp312-cp312-win_amd64.whl':'20fa9c7362a006776630b00b8a01919fedcf504a202b81358d32c5aef39956fe',
}


def fetch(ctx):
    return [str(ctx.fetch('https://download-r2.pytorch.org/whl/cu128/' + name.replace('+', '%2B'), digest, name))
            for name, digest in WHEELS.items()]
