"""Compresses the tiny model the way ComfyUI's own library does.

    python tools/make_comfy_files_reference.py crates/krea2/tests/data

Needs `pip install comfy-kitchen==0.2.45`. Run make_dit_reference.py first.
"""
import json
import sys

import torch
from comfy_kitchen.tensor.fp8 import TensorCoreFP8Layout
from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout
from comfy_kitchen.tensor.mxfp8 import TensorCoreMXFP8Layout
from comfy_kitchen.tensor.nvfp4 import TensorCoreNVFP4Layout
from safetensors.torch import load_file, save_file

data = sys.argv[1]
model = load_file(f"{data}/tiny-dit.safetensors")
inside = [k[: -len(".weight")] for k in model if k.startswith("blocks.") and k.endswith((".wq.weight", ".wk.weight", ".wv.weight", ".wo.weight", ".gate.weight", ".up.weight", ".down.weight"))]
note = lambda conf: torch.tensor(list(json.dumps(conf).encode()), dtype=torch.uint8)
as_int8 = lambda w, **k: TensorWiseINT8Layout.quantize(w, is_weight=True, **k)

# A whole checkpoint in int8, turned in groups of 64, with notes as tensors.
prefix, out = "model.diffusion_model.", {"vae.something": torch.zeros(1)}
for k, v in model.items():
    layer = k.removesuffix(".weight")
    if layer not in inside:
        out[prefix + k] = v
        continue
    turn = v.shape[1] % 64 == 0
    q, p = as_int8(v, per_channel=True, convrot=turn, convrot_groupsize=64)
    out[prefix + k], out[f"{prefix}{layer}.weight_scale"] = q, p.scale
    conf = {"format": "int8_tensorwise"} | ({"convrot": True, "convrot_groupsize": 64} if turn else {})
    out[f"{prefix}{layer}.comfy_quant"] = note(conf)
save_file({k: v.contiguous() for k, v in out.items()}, f"{data}/tiny-dit-int8.safetensors")

# Every way of compressing one weight, and what the library reads back.
torch.manual_seed(3)
w = torch.randn(6, 512) * 0.05
expected, files = {}, {"a": {}, "b": {"scaled_fp8": torch.empty(0, dtype=torch.float8_e4m3fn)}}
q, p = TensorCoreFP8Layout.quantize(w, scale=w.abs().max() / 448)
expected["fp8"] = expected["old"] = TensorCoreFP8Layout.dequantize(q, p)
files["a"] |= {"fp8.weight": q, "fp8.weight_scale": p.scale}
files["b"] |= {"old.weight": q, "old.scale_weight": p.scale}
listed = {"fp8": {"format": "float8_e4m3fn"}}
every = (torch.arange(256, dtype=torch.uint8)).view(torch.float8_e4m3fn)
files["b"]["every.weight"], expected["every"] = every, every.float().nan_to_num(7.0)
for name, k in {"one": dict(per_channel=False), "rows": dict(per_channel=True),
                "turned": dict(per_channel=True, convrot=True, convrot_groupsize=256)}.items():
    q, p = as_int8(w, **k)
    files["a"] |= {f"{name}.weight": q, f"{name}.weight_scale": p.scale}
    listed[name] = {"format": "int8_tensorwise"} | ({"convrot": True} if name == "turned" else {})
    expected[name] = TensorWiseINT8Layout.dequantize(q, p).float()
# A scale for every few numbers, in tiles of 128 rows. Some blocks are far smaller.
w2 = torch.randn(160, 480) * 0.05 * torch.logspace(-3, 0, 160)[:, None]
for name, layout in {"nvfp4": TensorCoreNVFP4Layout, "mxfp8": TensorCoreMXFP8Layout}.items():
    q, p = layout.quantize(w2)
    files["a"] |= {f"{name}.weight{k}": v for k, v in layout.state_dict_tensors(q, p).items()}
    listed[name] = {"format": name}
    expected[name] = layout.dequantize(q, p).float()
save_file(files["a"], f"{data}/comfy-new.safetensors", {"_quantization_metadata": json.dumps({"layers": listed})})
save_file(files["b"], f"{data}/comfy-old.safetensors")
save_file({k: v.float().contiguous().clone() for k, v in expected.items()}, f"{data}/comfy-expected.safetensors")
for k, v in expected.items():
    if k not in ("every", "nvfp4", "mxfp8"):
        print(k, "largest loss", (v - w).abs().max().item())

# What the library makes of the int8 ones as layers.
from comfy_kitchen.backends.eager.quantization import int8_linear

x = torch.randn(7, 512).to(torch.bfloat16)
layers = {"x": x}
for name in ("one", "rows", "turned"):
    q, scale = files["a"][f"{name}.weight"], files["a"][f"{name}.weight_scale"]
    layers[name] = int8_linear(x.float(), q, scale, out_dtype=torch.float32, convrot=name == "turned")
save_file({k: v.contiguous() for k, v in layers.items()}, f"{data}/comfy-int8-layers.safetensors")
