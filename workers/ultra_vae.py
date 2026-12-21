"""Single-image FLUX.2 encoder and UltraTex foreground decoder.

Only one VAE half is resident during a stage. The normalized latent uses
the FLUX.2 2x2 spatial packing into 128 channels expected by UltraTex.
"""

import torch
import torch.nn.functional as F
from safetensors import safe_open


class TextureVAE:
    latent_channels = 128

    def __init__(self, path, foreground=None):
        self.utx_encoder_id = f"flux2-vae-{path.stat().st_mtime_ns}-v1"
        self.weights = {}
        self.dtype = torch.bfloat16
        with safe_open(path, device="cpu", framework="pt") as f:
            self.mean = f.get_tensor("bn.running_mean").to("cuda")[None, :, None, None]
            self.scale = (f.get_tensor("bn.running_var").to("cuda") + 1e-4).sqrt()[None, :, None, None]
            if foreground is None:
                tensors = {k[8:]: f.get_tensor(k) for k in f.keys() if k.startswith("encoder.")}
            else:
                state = torch.load(foreground, map_location="cpu", weights_only=True)
                tensors = {k.removeprefix("decoder."): v for k, v in state.get("state_dict", state).items()}
                expected = {k[8:]: f.get_slice(k).get_shape() for k in f.keys() if k.startswith("decoder.")}
                if set(tensors) != set(expected) or any(list(tensors[k].shape) != expected[k] for k in tensors):
                    raise ValueError("The UltraTex foreground decoder does not match this FLUX.2 VAE")
        for key, value in tensors.items():
            layout = torch.channels_last if value.ndim == 4 else torch.contiguous_format
            self.weights[key] = value.to(device="cuda", dtype=self.dtype, memory_format=layout)

    @property
    def first_stage_model(self):
        # Used as a cache identity by UltraTex's offline condition encoder.
        return self

    def conv(self, x, key, stride=1):
        weight = self.weights[key + ".weight"]
        padding = 1 if weight.shape[-1] == 3 and stride == 1 else 0
        return F.conv2d(x, weight, self.weights[key + ".bias"], stride, padding)

    def norm(self, x, key):
        return F.group_norm(x, 32, self.weights[key + ".weight"], self.weights[key + ".bias"], 1e-6)

    def block(self, x, key):
        h = self.conv(F.silu(self.norm(x, key + ".norm1"), inplace=True), key + ".conv1")
        h = self.conv(F.silu(self.norm(h, key + ".norm2"), inplace=True), key + ".conv2")
        if x.shape[1] != h.shape[1]:
            x = self.conv(x, key + ".nin_shortcut")
        return h.add_(x)

    def middle(self, x):
        x = self.block(x, "mid.block_1")
        h = self.norm(x, "mid.attn_1.norm")
        q, k, v = [self.conv(h, "mid.attn_1." + key).flatten(2).transpose(1, 2).unsqueeze(1)
                   for key in ("q", "k", "v")]
        # Limit the softmax workspace even on builds lacking 512-dim flash attention.
        result = torch.cat([F.scaled_dot_product_attention(tile, k, v)
                            for tile in q.split(2048, dim=2)], dim=2)
        x = x + self.conv(result[:, 0].transpose(1, 2).reshape_as(x), "mid.attn_1.proj_out")
        return self.block(x, "mid.block_2")

    def encode(self, pixels):
        x = pixels.permute(0, 3, 1, 2).to(device="cuda", dtype=self.dtype)
        x = self.conv(x.mul(2).sub_(1), "conv_in")
        for level in range(4):
            for i in range(2):
                x = self.block(x, f"down.{level}.block.{i}")
            if level < 3:
                x = self.conv(F.pad(x, (0, 1, 0, 1)), f"down.{level}.downsample.conv", stride=2)
        x = self.middle(x)
        x = self.conv(F.silu(self.norm(x, "norm_out"), inplace=True), "conv_out")
        mean = self.conv(x, "quant_conv")[:, :32]
        return ((F.pixel_unshuffle(mean, 2).float() - self.mean) / self.scale).cpu()

    def decode(self, latent):
        x = F.pixel_shuffle(latent.to(device="cuda", dtype=torch.float32) * self.scale + self.mean, 2)
        x = self.conv(x.to(dtype=self.dtype, memory_format=torch.channels_last), "post_quant_conv")
        x = self.middle(self.conv(x, "conv_in"))
        for level in reversed(range(4)):
            for i in range(3):
                x = self.block(x, f"up.{level}.block.{i}")
            if level > 0:
                x = self.conv(F.interpolate(x, scale_factor=2, mode="nearest"), f"up.{level}.upsample.conv")
        x = self.conv(F.silu(self.norm(x, "norm_out"), inplace=True), "conv_out")
        return (x.permute(0, 2, 3, 1).float().mul_(0.5).add_(0.5).clamp_(0, 1)).cpu()
