"""Krea's own code on the tiny model of make_dit_reference.py, with pictures to edit in
front of the new one, as the editing LoRAs by conradlocke were trained and as
comfyui-krea2edit by lbouaraba (Apache-2.0) describes it, for crates/krea2/tests/dit.rs.

    python tools/make_dit_edit_reference.py <clone of krea-ai/krea-2> crates/krea2/tests/data
"""
import contextlib
import math
import sys

import torch
import torch.nn.functional as F
from einops import rearrange
from safetensors.torch import load_file, save_file

torch.compile = lambda *a, **k: (lambda f: f)
sys.path.insert(0, sys.argv[1])
import mmdit  # noqa: E402
import sampling  # noqa: E402

out = sys.argv[2]
# Added to the scores of the blocks, which are the only ones with this many tokens.
bias = None


def attention(q, k, v, mask=None, scale=None, gqa=False):
    share = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(share, 1), v.repeat_interleave(share, 1)
    if mask is not None:
        mask = torch.zeros(mask.shape).masked_fill(~mask, -math.inf)
        if bias is not None and mask.shape[-1] >= bias.shape[-1]:
            mask[..., :bias.shape[0], :bias.shape[1]] += bias
    x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
    return rearrange(torch.nan_to_num(x), "B H L D -> B L (H D)")


mmdit.attention = attention
mmdit.sdpa_kernel = lambda *_: contextlib.nullcontext()
cfg = mmdit.SingleMMDiTConfig(features=128, tdim=32, txtdim=40, heads=4, kvheads=2, multiplier=1, layers=2,
                              patch=2, channels=16, txtheads=2, txtkvheads=2, txtlayers=3)
model = mmdit.SingleStreamDiT(cfg).eval()
model.load_state_dict(load_file(f"{out}/tiny-dit.safetensors"))
old = load_file(f"{out}/tiny-dit-expected.safetensors")
context, noise = old["context"], old["noise"]
TEXT = context.shape[1]

torch.manual_seed(12)
# One of the same size, and one that is smaller by an odd number of tokens.
seen = [torch.randn(1, 16, 12, 8), torch.randn(1, 16, 6, 6)]


def velocity(x, t, seen, pulls):
    global bias
    new, place, mask = sampling.prepare(x, TEXT, 2, torch.ones(1, TEXT, dtype=torch.bool))
    text, place = place[:, :TEXT], place[:, TEXT:]
    tokens, places = [], []
    for i, s in enumerate(seen):
        a, b, _ = sampling.prepare(s, 0, 2, torch.ones(1, 0, dtype=torch.bool))
        b[..., 0] = i + 1
        b[..., 1] += (x.shape[2] - s.shape[2]) / 4
        b[..., 2] += (x.shape[3] - s.shape[3]) / 4
        tokens.append(a)
        places.append(b)
    known = sum(a.shape[1] for a in tokens)
    full = TEXT + known + new.shape[1]
    bias = torch.zeros(full, full)
    start = TEXT
    for a, pull in zip(tokens, pulls):
        bias[TEXT + known:, start:start + a.shape[1]] = math.log(pull)
        start += a.shape[1]
    y = model(img=torch.cat(tokens + [new], 1), context=context, t=torch.tensor([t]), pos=torch.cat([text] + places + [place], 1),
              mask=torch.ones(1, full, dtype=torch.bool))
    return rearrange(y[:, known:], "b (h w) (c p q) -> b c (h p) (w q)", h=x.shape[2] // 2, p=2, q=2)


result = {"seen.0": seen[0], "seen.1": seen[1]}
with torch.no_grad():
    result["one"] = velocity(noise, 0.7, seen[:1], [1]).contiguous()
    result["pulled"] = velocity(noise, 0.7, seen, [1, 4]).contiguous()
    x, times = noise, sampling.timesteps(24, 8, 256, 6400, mu=1.15)
    for a, b in zip(times, times[1:]):
        x = x + (b - a) * velocity(x, a, seen, [2, 1])
    result["latent"] = x.contiguous()
print({k: round(v.std().item(), 3) for k, v in result.items()}, (result["one"] - result["pulled"]).abs().max().item())
save_file(result, f"{out}/tiny-dit-edit-expected.safetensors")
