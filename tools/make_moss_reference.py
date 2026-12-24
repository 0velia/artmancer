"""One step of a tiny MOSS-Image, for crates/krea2/tests/moss.rs.

    python tools/make_moss_reference.py <MOSS-Image> crates/krea2/tests/data

<MOSS-Image> is https://github.com/OpenMOSS/MOSS-Image (Apache-2.0) at a8b4ca1. Its model
is written for ComfyUI, of which it needs only the attention, made here with PyTorch.
"""
import importlib.util
import sys
import types

import torch
from safetensors.torch import save_file


def attention(q, k, v, heads, skip_reshape):
    assert skip_reshape and q.shape[1] == heads
    return torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)


for name in ["comfy", "comfy.ldm", "comfy.ldm.modules", "comfy.ldm.modules.attention"]:
    sys.modules[name] = types.ModuleType(name)
sys.modules["comfy.ldm.modules.attention"].optimized_attention = attention
spec = importlib.util.spec_from_file_location("moss", f"{sys.argv[1]}/comfyui/moss-image/model.py")
moss = importlib.util.module_from_spec(spec)
spec.loader.exec_module(moss)

out = sys.argv[2]
torch.manual_seed(3)
model = moss.MOSSImageTransformer(dim=64, ffn_dim=96, num_heads=2, num_layers=3, text_dim=40, latent_channels=8,
                                  device="cpu", dtype=torch.float32, operations=torch.nn)
with torch.no_grad():
    for name, p in model.named_parameters():
        if "norm" in name:
            p.copy_(1 + torch.randn_like(p) * 0.2)
noise, text = torch.randn(1, 8, 6, 4), torch.randn(1, 7, 40)
with torch.no_grad():
    step = model(noise, torch.tensor([700.0]), text)
    all_layers, model.layers = model.layers, torch.nn.ModuleList([model.layers[0], model.layers[2]])
    skipped = model(noise, torch.tensor([700.0]), text)
    model.layers = all_layers
state = {k: v.clone().contiguous() for k, v in model.state_dict().items() if k != "rope.bands"}
save_file(state, f"{out}/tiny-moss.safetensors")
save_file({"noise": noise, "text": text, "step": step.contiguous(), "skipped": skipped.contiguous()}, f"{out}/tiny-moss-expected.safetensors")
print(len(state), step.std(), skipped.std())
