"""One step of a tiny Z-Image, and a tiny FLUX.1 VAE, for crates/krea2/tests/zimage.rs.

    python tools/make_zimage_reference.py crates/krea2/tests/data
"""
import sys

import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, ZImageTransformer2DModel
from safetensors.torch import save_file
from transformers import Qwen3Config, Qwen3Model

out = sys.argv[1]
torch.manual_seed(5)
model = ZImageTransformer2DModel(in_channels=4, dim=64, n_layers=3, n_heads=2, n_kv_heads=2, cap_feat_dim=40,
                                 axes_dims=[8, 12, 12], axes_lens=[128, 64, 64]).eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if "norm" in name:
            p.copy_(1 + torch.randn_like(p) * 0.2)
        elif "pad_token" in name:
            p.copy_(torch.randn_like(p))
# 35 tokens of picture and 7 of text: both are filled up. 64 and 32 are not.
state = {k: v.clone().contiguous() for k, v in model.state_dict().items()}
save_file(state, f"{out}/tiny-zimage.safetensors")
expected = {}
for name, (h, w), words in [("filled", (14, 10), 7), ("full", (16, 16), 32)]:
    noise, text = torch.randn(1, 4, h, w), torch.randn(1, words, 40)
    with torch.no_grad():
        # Time 0.7 of the scheduler, as its pipeline passes it.
        step = -model([noise[0].unsqueeze(1)], torch.tensor([1 - 0.7]), [text[0]], return_dict=False)[0][0].squeeze(1)
    expected |= {f"{name}.noise": noise, f"{name}.text": text, f"{name}.step": step.unsqueeze(0).contiguous()}
steps = FlowMatchEulerDiscreteScheduler(shift=3.0)
steps.set_timesteps(8, sigmas=torch.linspace(1.0, 1 / 8, 8).tolist())
expected["times"] = steps.sigmas.float()
save_file(expected, f"{out}/tiny-zimage-expected.safetensors")

vae = AutoencoderKL(block_out_channels=(32, 32, 32, 64), latent_channels=4, layers_per_block=1, scaling_factor=0.3611, shift_factor=0.1159,
                    use_quant_conv=False, use_post_quant_conv=False, down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4).eval()
latent = torch.randn(1, 4, 6, 5)
with torch.no_grad():
    picture = vae.decode(latent / vae.config.scaling_factor + vae.config.shift_factor).sample
save_file({k: v.clone().contiguous() for k, v in vae.state_dict().items() if k.startswith("decoder.")}, f"{out}/tiny-flux1-vae.safetensors")
save_file({"latent": latent, "picture": picture.contiguous()}, f"{out}/tiny-flux1-vae-expected.safetensors")
cfg = Qwen3Config(vocab_size=50, hidden_size=48, intermediate_size=80, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=16, rope_theta=1e6, rms_norm_eps=1e-6)
reader = Qwen3Model(cfg).eval()
ids = torch.tensor([[3, 9, 43, 7, 21, 5, 0, 12, 30]])
with torch.no_grad():
    read = reader(input_ids=ids, output_hidden_states=True).hidden_states[-2]
save_file({f"model.{k}": v.clone().contiguous() for k, v in reader.state_dict().items()}, f"{out}/tiny-qwen3.safetensors")
save_file({"ids": ids[0].int(), "read": read.contiguous()}, f"{out}/tiny-qwen3-expected.safetensors")
print(*[k for k in state if not k.startswith("layers.")], len(state), expected["times"], step.std(), picture.std(), sep="\n")

# The other way around, to start from a picture.
torch.manual_seed(6)
vae = AutoencoderKL(block_out_channels=(32, 32, 32, 64), latent_channels=4, layers_per_block=1, scaling_factor=0.3611, shift_factor=0.1159,
                    use_quant_conv=False, use_post_quant_conv=False, down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4).eval()
seen = torch.rand(1, 3, 32, 48) * 2 - 1
with torch.no_grad():
    read = (vae.encode(seen).latent_dist.mode() - vae.config.shift_factor) * vae.config.scaling_factor
save_file({k: v.clone().contiguous() for k, v in vae.state_dict().items() if k.startswith("encoder.")}, f"{out}/tiny-flux1-encoder.safetensors")
save_file({"seen": seen, "read": read.contiguous()}, f"{out}/tiny-flux1-encoder-expected.safetensors")
