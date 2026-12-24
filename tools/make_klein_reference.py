"""One step of a tiny FLUX.2 Klein, alone and with two pictures to edit, its times, and
what a tiny Qwen3 makes of a filled up prompt, for crates/krea2/tests/klein.rs.

    python tools/make_klein_reference.py crates/krea2/tests/data
"""
import sys

import torch
from diffusers import FlowMatchEulerDiscreteScheduler, Flux2KleinPipeline, Flux2Transformer2DModel
from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
from safetensors.torch import load_file, save_file
from transformers import Qwen3Config, Qwen3Model

out = sys.argv[1]
torch.manual_seed(6)
model = Flux2Transformer2DModel(in_channels=8, num_layers=2, num_single_layers=3, attention_head_dim=32, num_attention_heads=2, joint_attention_dim=30,
                                axes_dims_rope=(8, 8, 8, 8), guidance_embeds=False).eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if "norm_" in name and "out" not in name:
            p.copy_(1 + torch.randn_like(p) * 0.2)
state = {k: v.clone() for k, v in model.state_dict().items()}

# The names of the official file, where the last scale and shift stand the other way around.
official = {}
ends = {"x_embedder": "img_in", "context_embedder": "txt_in", "time_guidance_embed.timestep_embedder.linear_1": "time_in.in_layer",
        "time_guidance_embed.timestep_embedder.linear_2": "time_in.out_layer", "double_stream_modulation_img.linear": "double_stream_modulation_img.lin",
        "double_stream_modulation_txt.linear": "double_stream_modulation_txt.lin", "single_stream_modulation.linear": "single_stream_modulation.lin",
        "proj_out": "final_layer.linear"}
for a, b in ends.items():
    official[f"{b}.weight"] = state.pop(f"{a}.weight")
official["final_layer.adaLN_modulation.1.weight"] = torch.cat(state.pop("norm_out.linear.weight").chunk(2)[::-1])
for i in range(2):
    a, b = f"transformer_blocks.{i}", f"double_blocks.{i}"
    for side, ask in [("img", ["to_q", "to_k", "to_v"]), ("txt", ["add_q_proj", "add_k_proj", "add_v_proj"])]:
        official[f"{b}.{side}_attn.qkv.weight"] = torch.cat([state.pop(f"{a}.attn.{n}.weight") for n in ask])
        names = {"norm_q": "norm.query_norm.scale", "norm_k": "norm.key_norm.scale", "to_out.0": "proj.weight"}
        if side == "txt":
            names = {"norm_added_q": "norm.query_norm.scale", "norm_added_k": "norm.key_norm.scale", "to_add_out": "proj.weight"}
        for c, d in names.items():
            official[f"{b}.{side}_attn.{d}"] = state.pop(f"{a}.attn.{c}.weight")
        ff = "ff" if side == "img" else "ff_context"
        official[f"{b}.{side}_mlp.0.weight"] = state.pop(f"{a}.{ff}.linear_in.weight")
        official[f"{b}.{side}_mlp.2.weight"] = state.pop(f"{a}.{ff}.linear_out.weight")
for i in range(3):
    a, b = f"single_transformer_blocks.{i}.attn", f"single_blocks.{i}"
    for c, d in {"to_qkv_mlp_proj": "linear1.weight", "to_out": "linear2.weight", "norm_q": "norm.query_norm.scale", "norm_k": "norm.key_norm.scale"}.items():
        official[f"{b}.{d}"] = state.pop(f"{a}.{c}.weight")
assert not state, state.keys()
save_file({k: v.clone().contiguous() for k, v in official.items()}, f"{out}/tiny-klein.safetensors")

pipe = Flux2KleinPipeline
noise, text = torch.randn(1, 8, 5, 4), torch.randn(1, 7, 30)
seen = [torch.randn(1, 8, 5, 4), torch.randn(1, 8, 3, 6)]
expected = {"noise": noise, "text": text, "seen.0": seen[0], "seen.1": seen[1]}
for name, pictures in [("alone", []), ("edited", seen)]:
    x, ids = pipe._pack_latents(noise), pipe._prepare_latent_ids(noise)
    if pictures:
        x = torch.cat([x] + [pipe._pack_latents(p) for p in pictures], 1)
        ids = torch.cat([ids, pipe._prepare_image_ids(pictures)], 1)
    with torch.no_grad():
        y = model(hidden_states=x, encoder_hidden_states=text, timestep=torch.tensor([0.7]), img_ids=ids, txt_ids=pipe._prepare_text_ids(text), return_dict=False)[0]
    expected[f"{name}.step"] = y[:, :20].transpose(1, 2).reshape(1, 8, 5, 4).contiguous()
scheduler = FlowMatchEulerDiscreteScheduler(use_dynamic_shifting=True, time_shift_type="exponential")
for steps, tokens in [(4, 4096), (50, 4096), (4, 9000)]:
    scheduler.set_timesteps(sigmas=torch.linspace(1.0, 1 / steps, steps).tolist(), mu=compute_empirical_mu(tokens, steps))
    expected[f"times.{steps}.{tokens}"] = scheduler.sigmas.float().clone()
save_file(expected, f"{out}/tiny-klein-expected.safetensors")

cfg = Qwen3Config(vocab_size=50, hidden_size=48, intermediate_size=80, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                  head_dim=16, rope_theta=1e6, rms_norm_eps=1e-6)
reader = Qwen3Model(cfg).eval()
reader.load_state_dict({k.removeprefix("model."): v for k, v in load_file(f"{out}/tiny-qwen3.safetensors").items()})
ids = torch.tensor([[3, 9, 43, 7, 21, 5, 0, 12, 30] + [11] * 4])
with torch.no_grad():
    states = reader(input_ids=ids, attention_mask=(ids != 11).long(), output_hidden_states=True).hidden_states
read = torch.stack([states[k] for k in (1, 2, 3)], 1).permute(0, 2, 1, 3).reshape(1, 13, -1)
save_file({"ids": ids[0, :9].int(), "read": read.contiguous()}, f"{out}/tiny-qwen3-filled.safetensors")
print({k: v.std().item() for k, v in expected.items()})
