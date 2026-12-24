"""What a tiny Qwen3.5 sees in a picture and says next, for crates/krea2/tests/qwen35.rs.

    python tools/make_qwen35_reference.py crates/krea2/tests/data
"""
import sys

import torch
from safetensors.torch import save_file
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

out = sys.argv[1]
torch.manual_seed(5)
PAD = 45
cfg = Qwen3_5Config(
    text_config=dict(vocab_size=50, hidden_size=48, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=32, max_position_embeddings=512, rms_norm_eps=1e-6,
                     linear_key_head_dim=12, linear_value_head_dim=20, linear_num_key_heads=2, linear_num_value_heads=4,
                     rope_parameters=dict(rope_type="default", rope_theta=1e7, partial_rotary_factor=0.25,
                                          mrope_section=[2, 1, 1], mrope_interleaved=True)),
    vision_config=dict(depth=3, hidden_size=32, intermediate_size=48, num_heads=2, out_hidden_size=48, patch_size=16,
                       spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=36),
    image_token_id=PAD, vision_start_token_id=43, vision_end_token_id=44, video_token_id=46,
)
model = Qwen3_5ForConditionalGeneration(cfg).eval().float()
with torch.no_grad():
    for name, p in model.named_parameters():
        # Trained ones differ from head to head, and make larger steps than fresh ones.
        if name.endswith("dt_bias"):
            p.copy_(torch.linspace(-5, 1, len(p)))
        elif "linear_attn" in name and p.dim() == 2:
            p.mul_(8)
        elif "norm" in name and "visual" not in name:
            p.add_(torch.randn(len(p)) * 0.2)

# A picture of 128 x 96, cut up as the official image processor does it.
h, w = 96, 128
n = torch.arange(3 * h * w, dtype=torch.float64)
picture = torch.sin(n * 0.013).float().reshape(3, h, w)
rows, cols = h // 16, w // 16
patches = picture.reshape(3, rows // 2, 2, 16, cols // 2, 2, 16).permute(1, 4, 2, 5, 0, 3, 6)
patches = patches.reshape(rows * cols, 3, 1, 16, 16).repeat(1, 1, 2, 1, 1).reshape(rows * cols, -1)
grid = torch.tensor([[1, rows, cols]])
# Longer than two of the chunks in which the tables are worked out.
more = [(i * 7 + i * i) % 43 for i in range(150)]
ids = torch.tensor([[3, 9, 43] + [PAD] * (rows * cols // 4) + [44] + more])
kinds = (ids == PAD).int()
with torch.no_grad():
    seen = model.model.visual(patches, grid_thw=grid).pooler_output
    scores = model(input_ids=ids, pixel_values=patches, image_grid_thw=grid, mm_token_type_ids=kinds).logits[0]
    words = model(input_ids=ids[:, -150:]).logits[0]
    states = model.model(input_ids=ids[:, -150:]).last_hidden_state
save_file({k: v.clone().contiguous() for k, v in model.state_dict().items()}, f"{out}/tiny-qwen35.safetensors")
save_file({"ids": ids[0].int(), "seen": seen.contiguous(), "scores": scores.contiguous(), "words": words.contiguous(), "states": states.contiguous()},
          f"{out}/tiny-qwen35-expected.safetensors")
print(list(model.state_dict())[:3], seen.std(), scores.std(), words.std())
