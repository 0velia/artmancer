"""Runs Krea's own code on a tiny random model and saves what the Rust tests need.

    python tools/make_dit_reference.py <clone of krea-ai/krea-2> crates/krea2/tests/data

Two changes let Krea's code run without an NVIDIA card: the attention backend is
not forced to cuDNN, and nothing is compiled.
"""
import contextlib
import sys

import torch
import torch.nn.functional as F
from einops import rearrange
from safetensors.torch import save_file

torch.compile = lambda *a, **k: (lambda f: f)
sys.path.insert(0, sys.argv[1])
import mmdit  # noqa: E402
import sampling  # noqa: E402


def attention(q, k, v, mask=None, scale=None, gqa=False):
    share = q.shape[1] // k.shape[1]
    k, v = k.repeat_interleave(share, 1), v.repeat_interleave(share, 1)
    # Rows of padding have no allowed column: PyTorch gives NaN there on the CPU.
    x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
    return rearrange(torch.nan_to_num(x), "B H L D -> B L (H D)")


mmdit.attention = attention
mmdit.sdpa_kernel = lambda *_: contextlib.nullcontext()

torch.manual_seed(1)
cfg = mmdit.SingleMMDiTConfig(features=128, tdim=32, txtdim=40, heads=4, kvheads=2, multiplier=1, layers=2,
                              patch=2, channels=16, txtheads=2, txtkvheads=2, txtlayers=3)
model = mmdit.SingleStreamDiT(cfg).eval()
for p in model.parameters():
    torch.nn.init.normal_(p, std=0.12)

TEXT, PADDED, H, W = 7, 20, 12, 8
context = torch.randn(1, PADDED, 3, 40)
mask = torch.zeros(1, PADDED, dtype=torch.bool)
mask[:, :5] = True
mask[:, -2:] = True  # the prompt's end comes after the padding
kept = context[:, mask[0]]
assert kept.shape[1] == TEXT


class Encoder:
    def __call__(self, prompts):
        return context, mask


class Autoencoder:
    compression, channels = 8, 16

    def decode(self, x):
        self.latent = x
        return torch.zeros(1, 3, 8, 8)


# The official sampler casts the latent to bf16 for the decoder; keep f32 here.
ae = Autoencoder()
sampling.torch.bfloat16 = torch.float32
noise = torch.randn(1, 16, H, W, generator=torch.Generator().manual_seed(42))
img, pos, full = sampling.prepare(noise, PADDED, 2, mask)
with torch.no_grad():
    step = model(img=img, context=context, t=torch.tensor([0.7]), pos=pos, mask=full)
    sampling.sample(model, ae, Encoder(), ["x"], device="cpu", dtype=torch.float32, width=W * 8, height=H * 8,
                    steps=8, guidance=0.0, seed=42, mu=1.15)

out = sys.argv[2]
save_file({k: v.contiguous() for k, v in model.state_dict().items()}, f"{out}/tiny-dit.safetensors")
save_file({
    "context": kept.contiguous(), "noise": noise, "step": step.contiguous(), "latent": ae.latent.contiguous(),
    "times": torch.tensor(sampling.timesteps(24, 8, 256, 6400, mu=1.15)),
    "randn_1003": torch.randn(1003, generator=torch.Generator().manual_seed(2**40 + 9)),
}, f"{out}/tiny-dit-expected.safetensors")
print("step", step.std().item(), "latent", ae.latent.std().item())
