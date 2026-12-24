"""What the text model would say next, for crates/krea2/tests/text_and_vae.rs.

    python tools/make_write_reference.py crates/krea2/tests/data

Uses the small random model that make_text_and_vae_reference.py saved.
"""
import sys

import torch
from safetensors.torch import load_file, save_file
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

data = sys.argv[1]
# As in make_text_and_vae_reference.py.
cfg = Qwen3VLConfig(
    text_config=dict(vocab_size=50, hidden_size=48, intermediate_size=64, num_hidden_layers=5, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=16, max_position_embeddings=128, rms_norm_eps=1e-6,
                     rope_parameters=dict(rope_type="default", rope_theta=5e6, mrope_section=[4, 2, 2], mrope_interleaved=True)),
    vision_config=dict(depth=1, hidden_size=16, intermediate_size=16, num_heads=2, out_hidden_size=48, deepstack_visual_indexes=[]),
)
model = Qwen3VLForConditionalGeneration(cfg).eval()
weights = load_file(f"{data}/tiny-text.safetensors")
missing, unexpected = model.load_state_dict(weights, strict=False)
assert not unexpected and all("visual" in m or "lm_head" in m for m in missing), (missing, unexpected)
# The real model uses its word table for the answer too.
model.lm_head.weight = model.model.language_model.embed_tokens.weight
ids = load_file(f"{data}/tiny-text-vae-expected.safetensors")["ids"].long()[None]
with torch.no_grad():
    scores = model(input_ids=ids).logits[0]
save_file({"scores": scores.contiguous()}, f"{data}/tiny-write-expected.safetensors")
