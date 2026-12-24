"""Small random SeedVR2 models and what ByteDance's own code makes of them.

    python tools/make_upscaler_reference.py path/to/SeedVR crates/seedvr2/tests/data

SeedVR is https://github.com/ByteDance-Seed/SeedVR. Needs torch, diffusers,
einops, omegaconf and rotary-embedding-torch 0.5.3.
"""
import importlib.machinery
import sys
import types

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

code, out = sys.argv[1:]
sys.path.insert(0, code)


# The official code calls flash attention and apex, which need an NVIDIA card.
def varlen(q, k, v, cu_seqlens_q, cu_seqlens_k, **_):
    ends = cu_seqlens_q.tolist()
    parts = []
    for a, b in zip(ends[:-1], ends[1:]):
        x = [t[a:b].transpose(0, 1).float() for t in (q, k, v)]
        parts.append(F.scaled_dot_product_attention(*x).transpose(0, 1))
    return torch.cat(parts)


flash = types.ModuleType("flash_attn")
flash.flash_attn_varlen_func = varlen
flash.__spec__ = importlib.machinery.ModuleSpec("flash_attn", None)
sys.modules["flash_attn"] = flash
torch.Tensor.bfloat16 = lambda self: self  # so that the small numbers can be compared closely

from models.dit.nadit import NaDiT  # noqa: E402
from models.video_vae_v3.modules.attn_video_vae import VideoAutoencoderKLWrapper  # noqa: E402

torch.manual_seed(1)
LAYERS = 2
dit = NaDiT(
    vid_in_channels=9, vid_out_channels=4, vid_dim=96, txt_in_dim=32, txt_dim=96, emb_dim=6 * 96, heads=2, head_dim=128,
    expand_ratio=4, norm="rms", norm_eps=1e-5, ada="single", qk_bias=False, qk_rope=True, qk_norm="rms", patch_size=(1, 2, 2),
    num_layers=LAYERS, block_type=LAYERS * ["mmdit_sr"], window=LAYERS * [(4, 3, 3)],
    window_method=["720pwin_by_size_bysize", "720pswin_by_size_bysize"],
).eval()


def wave(*shape, speed):
    """Numbers that the Rust test can make too."""
    n = torch.arange(torch.Size(shape).numel(), dtype=torch.float64)
    return torch.sin(n * speed).float().reshape(shape)


# 40 x 34 patches: several windows of different sizes.
h, w = 80, 68
vid, txt = wave(h * w, 9, speed=0.37), wave(7, 32, speed=0.73)
with torch.no_grad():
    pred = dit(vid=vid, txt=txt, vid_shape=torch.tensor([[1, h, w]]), txt_shape=torch.tensor([[7]]), timestep=torch.tensor([1000.0])).vid_sample
weights = {k: v.clone().contiguous() for k, v in dit.state_dict().items()}
save_file(weights, f"{out}/tiny-dit.safetensors")

vae = VideoAutoencoderKLWrapper(
    act_fn="silu", block_out_channels=(8, 16, 32, 32), down_block_types=4 * ("DownEncoderBlock3D",), in_channels=3, latent_channels=4,
    layers_per_block=2, norm_num_groups=8, out_channels=3, slicing_sample_min_size=4, temporal_scale_num=2, inflation_mode="pad",
    up_block_types=4 * ("UpDecoderBlock3D",), spatial_downsample_factor=8, temporal_downsample_factor=4, use_quant_conv=False,
    use_post_quant_conv=False, freeze_encoder=False,
).eval()
# The first weights of upscale_conv only copy; the real ones do not.
for p in vae.parameters():
    p.data += 0.02 * torch.randn_like(p)
picture = wave(1, 3, 1, 48, 32, speed=0.11)
with torch.no_grad():
    latent = vae.encode(picture).posterior.mode()
    back = vae.decode(latent).sample
save_file({k: v.clone().contiguous() for k, v in vae.state_dict().items()}, f"{out}/tiny-vae.safetensors")
save_file(
    {"pred": pred.reshape(h, w, 4).contiguous(), "latent": latent[:, :, 0].contiguous(), "back": back.reshape(1, 3, 48, 32).contiguous()},
    f"{out}/expected.safetensors",
)
print(pred.std(), latent.shape, latent.std(), back.std())
