"""Tiny random versions of the text encoder and the decoder, run by the official libraries.

    python tools/make_text_and_vae_reference.py crates/krea2/tests/data
"""
import sys

import torch
from diffusers import AutoencoderKLQwenImage
from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
from safetensors.torch import save_file
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

out = sys.argv[1]
torch.manual_seed(3)

# Text: the padding sits between the prompt and the closing tokens, as in Krea's encoder.py.
cfg = Qwen3VLConfig(
    text_config=dict(vocab_size=50, hidden_size=48, intermediate_size=64, num_hidden_layers=5, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=16, max_position_embeddings=128, rms_norm_eps=1e-6,
                     rope_parameters=dict(rope_type="default", rope_theta=5e6, mrope_section=[4, 2, 2], mrope_interleaved=True)),
    vision_config=dict(depth=1, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=48, deepstack_visual_indexes=[]),
)
model = Qwen3VLForConditionalGeneration(cfg).eval()
PROMPT, PAD, END, SKIP, SELECT = 9, 6, 3, 2, (1, 2, 4)
ids = torch.randint(0, 40, (1, PROMPT + PAD + END))
mask = torch.ones_like(ids).bool()
mask[:, PROMPT:PROMPT + PAD] = False


def run(ids, mask):
    with torch.no_grad():
        states = model(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states
    return torch.stack([states[i] for i in SELECT], dim=2)


padded = run(ids, mask)[:, mask[0]][:, SKIP:]
packed = run(ids[mask][None], None)[:, SKIP:]
print("text: padding changes the result by", (padded - packed).abs().max().item())
keep = {k: v.contiguous() for k, v in model.state_dict().items() if "language_model" in k}
save_file(keep, f"{out}/tiny-text.safetensors")

# Decoder
vae = AutoencoderKLQwenImage(base_dim=8, z_dim=16, dim_mult=[1, 2, 4, 4]).eval()
latent = torch.randn(1, 16, 5, 7)
std = torch.tensor(vae.config.latents_std).view(1, -1, 1, 1, 1)
mean = torch.tensor(vae.config.latents_mean).view(1, -1, 1, 1, 1)
with torch.no_grad():
    raw = vae.decode(latent[:, :, None] * std + mean).sample
    # Random weights saturate or vanish: rescale the last layer so the range is used.
    vae.decoder.conv_out.weight.mul_(0.4 / raw.std())
    image = vae.decode(latent[:, :, None] * std + mean).sample[:, :, 0]
print("decoder: std", image.std().item(), "at the limits", (image.abs() == 1).float().mean().item())
save_file({k: v.contiguous() for k, v in vae.state_dict().items() if k.startswith(("decoder", "post_quant"))},
          f"{out}/tiny-vae.safetensors")
save_file({"ids": ids[mask].int(), "text_padded": padded.contiguous(), "text_packed": packed.contiguous(),
           "latent": latent, "image": image.contiguous()}, f"{out}/tiny-text-vae-expected.safetensors")

# Names in the original file, which ComfyUI uses, against the official ones: every
# original name goes through the diffusers converter with a number as its tensor.
names = ["conv2.weight", "conv2.bias"]
names += [f"decoder.{n}.{t}" for n in ("conv1", "head.2", "middle.1.to_qkv", "middle.1.proj") for t in ("weight", "bias")]
names += ["decoder.head.0.gamma", "decoder.middle.1.norm.gamma"]
blocks = ["middle.0", "middle.2"] + [f"upsamples.{i}" for i in range(15) if i not in (3, 7, 11)]
for b in blocks:
    names += [f"decoder.{b}.residual.{i}.gamma" for i in (0, 3)]
    names += [f"decoder.{b}.residual.{i}.{t}" for i in (2, 6) for t in ("weight", "bias")]
names += [f"decoder.upsamples.4.shortcut.{t}" for t in ("weight", "bias")]
names += [f"decoder.upsamples.{i}.resample.1.{t}" for i in (3, 7, 11) for t in ("weight", "bias")]
converted = convert_wan_vae_to_diffusers({n: torch.tensor(i) for i, n in enumerate(names)})
with open(f"{out}/vae-names.txt", "w", newline="\n") as f:
    for official, i in sorted(converted.items()):
        f.write(f"{official} {names[int(i)]}\n")
