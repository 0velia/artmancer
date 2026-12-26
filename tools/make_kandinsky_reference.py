"""A small random Kandinsky ImageSR 2.0 network, and what the official code makes of it.

    python tools/make_kandinsky_reference.py crates/kandinsky/tests/data

The block and the tiles are written after src/kandinsky_image_sr of
https://github.com/kandinskylab/kandinsky-image-sr (MIT) at
f8119222e190be41486adda7c5153751c198ff39. The layers in them come from Diffusers.
Needs torch and diffusers 0.41 or newer.
"""
import math
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.transformers import transformer_kandinsky as k
from safetensors.torch import save_file

out = sys.argv[1]
torch.Tensor.bfloat16 = lambda self: self  # so that the small numbers can be compared closely
torch.manual_seed(1)
DIM, HEAD, LAYERS, TIMES, TIME_DIM = 256, 128, 2, 26, 32
to = torch.Tensor.to
torch.Tensor.to = lambda self, *a, **kw: to(self, *[torch.float32 if x is torch.bfloat16 else x for x in a], **kw)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attention_norm = nn.LayerNorm(DIM, elementwise_affine=False)
        self.self_attention = k.Kandinsky5Attention(DIM, HEAD)
        self.feed_forward_norm = nn.LayerNorm(DIM, elementwise_affine=False)
        self.feed_forward = k.Kandinsky5FeedForward(DIM, DIM)
        # The first files have this layer, later ones only what comes out of it.
        self.visual_modulation = k.Kandinsky5Modulation(TIME_DIM, DIM, 9)
        nn.init.normal_(self.visual_modulation.out_layer.weight, std=0.1)
        self.register_buffer("xattn_bias_table", 0.3 * torch.randn(TIMES, DIM))

    def write_out(self, times):
        attn, _, ff = self.visual_modulation(times).chunk(3, dim=-1)
        self.register_buffer("visual_modulation_table", torch.cat([attn, ff], dim=-1))

    def forward(self, x, rope, index):
        attn, ff = self.visual_modulation_table.index_select(0, index).unsqueeze(1).chunk(2, dim=-1)
        shift, scale, gate = torch.chunk(attn, 3, dim=-1)
        y = self.self_attention_norm(x) * (scale + 1.0) + shift
        x = x + gate * self.self_attention(y, rotary_emb=rope)
        x = x + self.xattn_bias_table.index_select(0, index).unsqueeze(1)
        shift, scale, gate = torch.chunk(ff, 3, dim=-1)
        y = self.feed_forward_norm(x) * (scale + 1.0) + shift
        return x + gate * self.feed_forward(y)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("time_embed_table", torch.randn(TIMES, TIME_DIM))
        self.visual_embeddings = k.Kandinsky5VisualEmbeddings(16, DIM, (1, 2, 2))
        self.visual_rope_embeddings = k.Kandinsky5RoPE3D((32, 48, 48))
        self.visual_transformer_blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.out_layer = k.Kandinsky5OutLayer(DIM, TIME_DIM, 16, (1, 2, 2))
        nn.init.normal_(self.out_layer.modulation.out_layer.weight, std=0.1)

    def forward(self, x, index):
        x = self.visual_embeddings(x)
        shape = x.shape[:-1]
        places = [torch.arange(n) for n in shape[1:]]
        rope = self.visual_rope_embeddings(shape, places, (1.0, 1.0, 1.0))
        x, rope = k.fractal_flatten(x, rope, shape, block_mask=False)
        for block in self.visual_transformer_blocks:
            x = block(x, rope, index)
        x = k.fractal_unflatten(x, shape, block_mask=False)
        return self.out_layer(x, None, self.time_embed_table.index_select(0, index))


def wave(*shape, speed):
    """Numbers that the Rust test can make too."""
    n = torch.arange(torch.Size(shape).numel(), dtype=torch.float64)
    return torch.sin(n * speed).float().reshape(shape)


net = Net().eval()
expected = {}
with torch.no_grad():
    for block in net.visual_transformer_blocks:
        block.write_out(net.time_embed_table)
    # Not square, so that rows and columns cannot be mixed up.
    expected["way"] = net(wave(1, 1, 24, 16, 16, speed=0.37), torch.tensor([19]))[0, 0].clone().contiguous()
weights = {n: v.clone().contiguous() for n, v in net.state_dict().items()}
save_file({n: v for n, v in weights.items() if ".visual_modulation." not in n}, f"{out}/tiny-dit.safetensors")
save_file({n: v for n, v in weights.items() if ".visual_modulation." in n}, f"{out}/tiny-first.safetensors")


def tile_positions(length, tile, stride):
    if length <= tile:
        return [0]
    positions = list(range(0, length - tile, stride))
    if positions[-1] + tile < length:
        positions.append(length - tile)
    return positions


def window(height, width, top, bottom, left, right):
    wy = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(height) / height)
    wx = 0.5 - 0.5 * torch.cos(2 * math.pi * torch.arange(width) / width)
    if top:
        wy[: height // 2] = 1.0
    if bottom:
        wy[height // 2 :] = 1.0
    if left:
        wx[: width // 2] = 1.0
    if right:
        wx[width // 2 :] = 1.0
    return wy[:, None] * wx[None, :]


def tiled(rgb, factor, work, size=1024):
    side = size // factor
    stride = max(1, int(side * 0.75))
    _, _, h, w = rgb.shape
    padded = F.pad(rgb, (0, max(0, side - w), 0, max(0, side - h)), mode="replicate")
    tops, lefts = (tile_positions(n, side, stride) for n in padded.shape[-2:])
    total = torch.zeros(1, 3, padded.shape[-2] * factor, padded.shape[-1] * factor)
    weights = torch.zeros_like(total[:, :1])
    for r, t in enumerate(tops):
        for c, l in enumerate(lefts):
            tile = padded[:, :, t : t + side, l : l + side]
            if factor != 1:
                tile = F.interpolate(tile, size=(size, size), mode="bicubic", align_corners=False)
            made = work(tile.clamp(0.0, 1.0), r * len(lefts) + c)
            share = window(size, size, r == 0, r == len(tops) - 1, c == 0, c == len(lefts) - 1)[None, None]
            at = (..., slice(t * factor, t * factor + size), slice(l * factor, l * factor + size))
            total[at] += made * share
            weights[at] += share
    return (total / weights.clamp_min(1e-6))[:, :, : h * factor, : w * factor][0]


# Each tile gets darker in its own way, which shows how they are melted together.
for factor, (h, w) in {1: (700, 1500), 2: (300, 900), 4: (300, 520)}.items():
    rgb = ((wave(h, w, 3, speed=0.011) + 1) * 127.5).to(torch.uint8).permute(2, 0, 1)[None] / 255.0
    made = tiled(rgb, factor, lambda x, i: x * (1 - 0.1 * i))
    # Every 331st value is enough.
    expected[f"tiles_{factor}"] = made.flatten()[::331].clone()
save_file(expected, f"{out}/expected.safetensors")
