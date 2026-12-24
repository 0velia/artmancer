"""A tiny Qwen Image 2.1 VAE turns a latent into a picture and back, for crates/krea2/tests/qwen21.rs.

    python tools/make_qwen21_vae_reference.py crates/krea2/tests/data
"""
import sys

import torch
from diffusers import AutoencoderKLQwenImage21
from safetensors.torch import save_file

out = sys.argv[1]
torch.manual_seed(5)
vae = AutoencoderKLQwenImage21(base_dim=4, decoder_base_dim=3).eval()
latent = torch.randn(1, 64, 5, 4)
std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
with torch.no_grad():
    raw = vae.decode(latent[:, :, None] * std + mean).sample
    # Random weights saturate or vanish: rescale the last layer so the range is used.
    vae.decoder.conv_out.weight.mul_(0.4 / raw.std())
    picture = vae.decode(latent[:, :, None] * std + mean).sample[:, :, 0]
state = {k: v.contiguous() for k, v in vae.state_dict().items() if k.startswith(("decoder", "post_quant"))}
save_file(state, f"{out}/tiny-qwen21-vae.safetensors")
save_file({"latent": latent, "picture": picture.contiguous()}, f"{out}/tiny-qwen21-vae-expected.safetensors")
print(*state, picture.shape, picture.std(), sep="\n")

# The other way. Few rows would hide how far a pixel's effect goes.
h, w = 416, 96
n = torch.arange(4 * h * w, dtype=torch.float64)
seen = torch.sin(n * 0.013).float().reshape(1, 4, h, w)
with torch.no_grad():
    back = (vae.encode(seen[:, :, None]).latent_dist.mode() - mean) / std
state = {k: v.contiguous() for k, v in vae.state_dict().items() if k.startswith(("encoder", "quant"))}
save_file(state, f"{out}/tiny-qwen21-encoder.safetensors")
save_file({"latent": back[:, :, 0].contiguous()}, f"{out}/tiny-qwen21-encoder-expected.safetensors")
print(*state, back.shape, back.std(), sep="\n")
