"""A tiny FLUX.2 VAE turns a latent into a picture, for crates/krea2/tests/flux2_vae.rs.

    python tools/make_flux2_vae_reference.py crates/krea2/tests/data
"""
import sys

import torch
from diffusers import AutoencoderKLFlux2, Flux2Pipeline
from safetensors.torch import save_file

out = sys.argv[1]
torch.manual_seed(4)
# The decoder is narrower than the encoder, as in the small version.
vae = AutoencoderKLFlux2(block_out_channels=(32, 32, 32, 32), decoder_block_out_channels=(32, 32, 64, 64), latent_channels=4, layers_per_block=1).eval()
vae.bn.running_mean.copy_(torch.randn(16) * 0.3)
vae.bn.running_var.copy_(torch.rand(16) * 3)
latent = torch.randn(1, 16, 5, 4)
mean = vae.bn.running_mean.view(1, -1, 1, 1)
std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps)
with torch.no_grad():
    picture = vae.decode(Flux2Pipeline._unpatchify_latents(latent * std + mean)).sample
state = {k: v.clone().contiguous() for k, v in vae.state_dict().items() if k != "bn.num_batches_tracked"}
seen = torch.rand(1, 3, 32, 48) * 2 - 1
with torch.no_grad():
    read = (Flux2Pipeline._patchify_latents(vae.encode(seen).latent_dist.mode()) - mean) / std
save_file(state, f"{out}/tiny-flux2-vae.safetensors")
save_file({"latent": latent, "picture": picture.contiguous(), "seen": seen, "read": read.contiguous()}, f"{out}/tiny-flux2-vae-expected.safetensors")
print(*state, picture.shape, picture.std(), sep="\n")
