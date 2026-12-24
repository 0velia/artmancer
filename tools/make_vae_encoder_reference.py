"""A tiny random encoder of the Qwen Image VAE, run by diffusers, and its names in the
original file, for crates/krea2/tests/text_and_vae.rs.

    python tools/make_vae_encoder_reference.py crates/krea2/tests/data
"""
import sys

import torch
from diffusers import AutoencoderKLQwenImage
from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
from safetensors.torch import save_file

out = sys.argv[1]
torch.manual_seed(8)
vae = AutoencoderKLQwenImage(base_dim=8, z_dim=16, dim_mult=[1, 2, 4, 4]).eval()
std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1)
mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1)
h, w = 256, 48
picture = torch.sin(torch.arange(3 * h * w, dtype=torch.float64) * 0.013).float().view(1, 3, 1, h, w)
with torch.no_grad():
    latent = (vae.encode(picture).latent_dist.mode()[:, :, 0] - mean) / std
print("encoder: std", latent.std().item())
save_file({k: v.contiguous() for k, v in vae.state_dict().items() if k.startswith(("encoder", "quant"))}, f"{out}/tiny-vae-encoder.safetensors")
save_file({"latent": latent.contiguous()}, f"{out}/tiny-vae-encoder-expected.safetensors")

names = ["conv1.weight", "conv1.bias"]
names += [f"encoder.{n}.{t}" for n in ("conv1", "head.2", "middle.1.to_qkv", "middle.1.proj") for t in ("weight", "bias")]
names += ["encoder.head.0.gamma", "encoder.middle.1.norm.gamma"]
for b in ["middle.0", "middle.2"] + [f"downsamples.{i}" for i in range(11) if i not in (2, 5, 8)]:
    names += [f"encoder.{b}.residual.{i}.gamma" for i in (0, 3)]
    names += [f"encoder.{b}.residual.{i}.{t}" for i in (2, 6) for t in ("weight", "bias")]
names += [f"encoder.downsamples.{i}.shortcut.{t}" for i in (3, 6) for t in ("weight", "bias")]
names += [f"encoder.downsamples.{i}.resample.1.{t}" for i in (2, 5, 8) for t in ("weight", "bias")]
converted = convert_wan_vae_to_diffusers({n: torch.tensor(i) for i, n in enumerate(names)})
with open(f"{out}/vae-encoder-names.txt", "w", newline="\n") as f:
    for official, i in sorted(converted.items()):
        f.write(f"{official} {names[int(i)]}\n")
