"""Runs the code of Pixaroma's Krea2 Enhancer on Krea's own text layers, with the tiny
model of make_dit_reference.py, and saves what the Rust test needs.

    python tools/make_boost_reference.py <krea-ai/krea-2> <ComfyUI-Pixaroma> crates/krea2/tests/data
"""
import sys

import torch
import torch.nn.functional as F
from einops import rearrange
from safetensors.torch import load_file, save_file

torch.compile = lambda *a, **k: (lambda f: f)
krea, pixaroma, out = sys.argv[1:]
sys.path[:0] = [krea, f"{pixaroma}/nodes"]
import _krea2_enhancer_helpers as enhancer  # noqa: E402
import mmdit  # noqa: E402

mmdit.attention = lambda q, k, v, mask=None, scale=None, gqa=False: rearrange(
    F.scaled_dot_product_attention(q, k, v, scale=scale), "B H L D -> B L (H D)")

cfg = mmdit.SingleMMDiTConfig(features=128, tdim=32, txtdim=40, heads=4, kvheads=2, multiplier=1, layers=2,
                              patch=2, channels=16, txtheads=2, txtkvheads=2, txtlayers=3)
model = mmdit.SingleStreamDiT(cfg).eval()
model.load_state_dict(load_file(f"{out}/tiny-dit.safetensors"))
context = load_file(f"{out}/tiny-dit-expected.safetensors")["context"]

# The tiny model has 3 layers of 40 numbers, which still make 24 parts.
enhancer.KREA2_TAP_LAYERS, enhancer.KREA2_TAP_DIM, enhancer.KREA2_CHUNK_DIM = (0, 1, 2), 40, 5
forward = mmdit.TextFusionBlock.forward
mmdit.TextFusionBlock.forward = lambda self, x, mask=None, transformer_options=None: forward(self, x, mask)

with torch.no_grad():
    made = {f"strength {s}": model.txtmlp(enhancer.enhanced_txtfusion_forward(model.txtfusion, context, strength=s)).contiguous()
            for s in (0.0, 0.05, 0.5, 2.0)}
    assert torch.allclose(made["strength 0.0"], model.txtmlp(model.txtfusion(context)))
for name, t in made.items():
    print(name, (t - made["strength 0.0"]).std().item() / t.std().item())
save_file(made, f"{out}/tiny-boost-expected.safetensors")
