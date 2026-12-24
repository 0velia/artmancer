"""What Qwen3-VL sees in a picture and says next, for crates/krea2/tests/vision.rs.

    python tools/make_vision_reference.py crates/krea2/tests/data
"""
import sys

import torch
from safetensors.torch import save_file
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

out = sys.argv[1]
torch.manual_seed(5)
PAD = 45
cfg = Qwen3VLConfig(
    text_config=dict(vocab_size=50, hidden_size=48, intermediate_size=64, num_hidden_layers=5, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=16, max_position_embeddings=128, rms_norm_eps=1e-6,
                     rope_parameters=dict(rope_type="default", rope_theta=5e6, mrope_section=[4, 2, 2], mrope_interleaved=True)),
    vision_config=dict(depth=4, hidden_size=32, intermediate_size=48, num_heads=2, out_hidden_size=48, patch_size=16,
                       spatial_merge_size=2, temporal_patch_size=2, num_position_embeddings=36, deepstack_visual_indexes=[0, 2]),
    image_token_id=PAD, vision_start_token_id=43, vision_end_token_id=44, video_token_id=46,
)
model = Qwen3VLForConditionalGeneration(cfg).eval()
model.lm_head.weight = model.model.language_model.embed_tokens.weight

# A picture of 128 x 96, cut up as the official image processor does it.
h, w = 96, 128
n = torch.arange(3 * h * w, dtype=torch.float64)
picture = torch.sin(n * 0.013).float().reshape(3, h, w)
rows, cols = h // 16, w // 16
patches = picture.reshape(3, rows // 2, 2, 16, cols // 2, 2, 16).permute(1, 4, 2, 5, 0, 3, 6)
patches = patches.reshape(rows * cols, 3, 1, 16, 16).repeat(1, 1, 2, 1, 1).reshape(rows * cols, -1)
grid = torch.tensor([[1, rows, cols]])
tokens = rows * cols // 4
ids = torch.tensor([[3, 9, 43] + [PAD] * tokens + [44, 7, 21, 5, 13]])
kinds = (ids == PAD).int()
with torch.no_grad():
    seen = model.model.visual(patches, grid_thw=grid)
    scores = model(input_ids=ids, pixel_values=patches, image_grid_thw=grid, mm_token_type_ids=kinds).logits[0]
keep = {k: v.clone().contiguous() for k, v in model.state_dict().items() if "lm_head" not in k}
save_file(keep, f"{out}/tiny-vision.safetensors")
save_file({"ids": ids[0].int(), "seen": seen.pooler_output.contiguous(), "deep": torch.stack(list(seen.deepstack_features)),
           "scores": scores.contiguous()}, f"{out}/tiny-vision-expected.safetensors")

# Two pictures with words between, as Qwen Image 2.1 reads them: the last layer before its norm.
h2, w2 = 64, 96
second = torch.sin(torch.arange(3 * h2 * w2, dtype=torch.float64) * 0.017).float().reshape(3, h2, w2)
cut = second.reshape(3, 2, 2, 16, 3, 2, 16).permute(1, 4, 2, 5, 0, 3, 6).reshape(24, 3, 1, 16, 16).repeat(1, 1, 2, 1, 1).reshape(24, -1)
ids = torch.tensor([[3, 9, 43] + [PAD] * tokens + [44, 7, 43] + [PAD] * 6 + [44, 21, 5]])
grid = torch.tensor([[1, rows, cols], [1, 4, 6]])
last = []
model.model.language_model.layers[-1].register_forward_hook(lambda m, i, o: last.append(o[0] if isinstance(o, tuple) else o))
with torch.no_grad():
    model(input_ids=ids, pixel_values=torch.cat([patches, cut]), image_grid_thw=grid, mm_token_type_ids=(ids == PAD).int())
save_file({"ids": ids[0].int(), "last": last[-1].reshape(ids.shape[1], -1).contiguous()}, f"{out}/tiny-vision-two-expected.safetensors")
print(seen.pooler_output.std(), scores.std())
