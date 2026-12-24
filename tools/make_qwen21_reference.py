"""Two steps of a tiny Qwen Image 2.1, for crates/krea2/tests/qwen21.rs.

    python tools/make_qwen21_reference.py crates/krea2/tests/data
"""
import sys

import torch
from diffusers import QwenImage21Transformer2DModel
from safetensors.torch import save_file

out = sys.argv[1]
torch.manual_seed(6)
model = QwenImage21Transformer2DModel(in_channels=8, out_channels=8, num_layers=3, attention_head_dim=32, num_attention_heads=2,
                                      context_in_dim=40, axes_dims_rope=(4, 14, 14)).eval()
with torch.no_grad():
    for name, p in model.named_parameters():
        if "norm_q" in name or "norm_k" in name:
            p.copy_(1 + torch.randn_like(p) * 0.2)
        elif "text_norm" in name:
            p.copy_(torch.randn_like(p) * 0.2)
ROWS, COLS, WORDS = 6, 4, 7
noise, text = torch.randn(1, 8, ROWS, COLS), torch.randn(1, WORDS, 40)
# The picture's places are counted in groups of 2 x 2.
places = torch.tensor([[False] * WORDS + [True] * (ROWS * COLS // 4)])


def step(t):
    with torch.no_grad():
        y = model(noise.flatten(2).transpose(1, 2), text, torch.tensor([t]), [[(1, ROWS, COLS)]], places).sample
    return y[:, WORDS:].transpose(1, 2).reshape(1, 8, ROWS, COLS).contiguous()


steps = {"early": step(0.9), "late": step(0.25)}
save_file({k: v.clone().contiguous() for k, v in model.state_dict().items()}, f"{out}/tiny-qwen21.safetensors")
save_file({"noise": noise, "text": text, **steps}, f"{out}/tiny-qwen21-expected.safetensors")

# With a picture to edit: some words, its 5 x 2 groups of four, more words.
BEFORE, HIGH, WIDE = 3, 10, 4
AFTER = 6
torch.manual_seed(7)
edited, text = torch.randn(1, 8, HIGH, WIDE), torch.randn(1, BEFORE + HIGH * WIDE // 4 + AFTER, 40)
places = torch.tensor([[False] * BEFORE + [True] * (HIGH * WIDE // 4) + [False] * AFTER + [True] * (ROWS * COLS // 4)])
flat = lambda x: x.flatten(2).transpose(1, 2)
with torch.no_grad():
    y = model(torch.cat([flat(edited), flat(noise)], 1), text, torch.tensor([0.7]), [[(1, HIGH, WIDE), (1, ROWS, COLS)]], places).sample
y = y[:, -ROWS * COLS:].transpose(1, 2).reshape(1, 8, ROWS, COLS).contiguous()
# Another one after the first and one more word.
other, text_two = torch.randn(1, 8, 4, 6), torch.randn(1, 3 + 10 + 1 + 6 + 5, 40)
places = torch.tensor([[False] * 3 + [True] * 10 + [False] + [True] * 6 + [False] * 5 + [True] * (ROWS * COLS // 4)])
with torch.no_grad():
    z = model(torch.cat([flat(edited), flat(other), flat(noise)], 1), text_two, torch.tensor([0.7]), [[(1, HIGH, WIDE), (1, 4, 6), (1, ROWS, COLS)]], places).sample
z = z[:, -ROWS * COLS:].transpose(1, 2).reshape(1, 8, ROWS, COLS).contiguous()
save_file({"edited": edited, "text": text, "noise": noise, "step": y, "other": other, "text_two": text_two, "step_two": z}, f"{out}/tiny-qwen21-edit-expected.safetensors")
print(*model.state_dict(), steps["early"].std(), steps["late"].std(), sep="\n")
