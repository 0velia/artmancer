# Model Sources, Revisions & Checksums (Artmancer AMD Vulkan)

**Last Updated:** 2026-12-25 (C14)  
**Target Storage Layout:** `<models_dir>/` (`diffusion_models/`, `text_encoders/`, `vae/`, `loras/`, and `z_image_turbo/`)  
**Verification Policy:** All newly procured weights were downloaded with HTTP Range resume support and verified against Hugging Face LFS SHA-256 digests without overwriting existing files.

---

## 1. C12 Newly Procured & Reused Weights

| Model Family | Component | File Path (relative to `<models_dir>/`) | Hugging Face Repo & Revision | License | Quantization | Size (Bytes) | SHA-256 | Source / Status |
|---|---|---|---|---|---|---:|---|---|
| **FLUX.2 Klein 4B** | DiT | `diffusion_models\flux-2-klein-4b-fp8.safetensors` | `black-forest-labs/FLUX.2-klein-4b-fp8` (`5b4408e59397a4a37ccb46afe426d8ed86379441`) | `apache-2.0` | FP8 | `4,070,624,520` | `97ed34fe0567e436200f2faee3939b88f2b5d99f8af2a4dc16532c4245c0ccb6` | Downloaded & verified |
| **FLUX.2 Klein 4B** | Text Encoder | `text_encoders/qwen_3_4b.safetensors` *(reused)* | Local existing weight (also `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` in `z_image_turbo/`) | `apache-2.0` | BF16 | `8,044,966,688` | `6c671498573ac2f7a5501502ccce8d2b08ea6ca2f661c458e...` | Reused existing |
| **FLUX.2 Klein 4B / MOSS-Image** | VAE | `vae\flux2-vae.safetensors` *(reused)* | Local existing weight | `apache-2.0` | BF16/FP32 | `336,211,292` | `d64f3a68e1cc4f9f4e29b6e0da38a0204fe9a49f2d4053f0e...` | Reused existing |
| **MOSS-Image** | DiT | `diffusion_models\moss_image_sft_int8_convrot.safetensors` | `Comfy-Org/MOSS-Image` (`2929efe3cdd5a08aa9e29437e7a5a7f6d9d1f155`) | `apache-2.0` | INT8 ConvRot | `5,413,698,958` | `b4d1475bc7eeffd7b809e82ea13a1fba1fb85c4e18365af3813722faa5c0fe4f` | Downloaded & verified |
| **MOSS-Image** | Text Encoder *(uncensored)* | `text_encoders\Qwen3.5-9B-abliterated_int8_convrot.safetensors` | `beycanai/Qwen-LM` (`65be86eff5aa3a40f8431b30b04e3230f3d72b1a`) | `apache-2.0` | INT8 ConvRot | `9,471,076,556` | `e7ba909fd9d9e2557eb566e00ffb34226706f3e7425dc3f187246382edc282f6` | Downloaded & verified |
| **MOSS-Image** | Tokenizer | `crates/krea2/assets/qwen35-tokenizer.json` *(in repo)* | Repository asset (`crates/krea2/assets/qwen35-tokenizer.json`, Qwen3.5 / Hugging Face `tokenizer.json`) | `apache-2.0` (see `crates/krea2/assets/diffusers-LICENSE.txt` / `THIRD_PARTY_NOTICES.md`) | JSON | `10,079,779` | — | Reused from repo |
| **Qwen Image 2.1 Turbo** | DiT | `diffusion_models\qwen_image_2.1_turbo_int8_convrot.safetensors` | `Comfy-Org/Qwen-Image-2.1` (`aacf31a6d48e707f352ecba714cee0680da3479b`) | Qwen Research License (`other`) | INT8 ConvRot | `7,256,787,829` | `8144a0182964aa8403ad6dbc011db837304167d235161b9aabaa8532e967314c` | Downloaded & verified |
| **Qwen Image 2.1 Turbo** | Text Encoder *(uncensored)* | `text_encoders\Qwen3-VL-8B-Instruct-abliterated_int8_convrot.safetensors` | `beycanai/Qwen-LM` (`65be86eff5aa3a40f8431b30b04e3230f3d72b1a`) | `apache-2.0` | INT8 ConvRot | `10,979,853,342` | `b37cc29a3bb8e8c4dc09b19909919abd8016195af6ddaad99b0eae8e252b34f6` | Downloaded & verified |
| **Qwen Image 2.1 Turbo** | VAE | `vae\qwen_image_2.1_vae_bf16.safetensors` | `Comfy-Org/Qwen-Image-2.1` (`aacf31a6d48e707f352ecba714cee0680da3479b`) | Qwen Research License (`other`) | BF16 | `675,509,688` | `bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9` | Downloaded & verified |
| **SeedVR2 7B** | DiT Upscaler | `diffusion_models\seedvr2_7b_int8_convrot.safetensors` | `Comfy-Org/SeedVR2` (`a31b4bb015e3857e08f4172b5e4c2d5e373a1e38`) | `apache-2.0` | INT8 ConvRot | `8,334,897,976` | `5aa0d25fc9d35e449b659d0c9a5dcb22e2a4fa04032101b95a39da42b32c1be6` | Downloaded & verified |
| **SeedVR2 7B** | VAE | `vae\ema_vae_fp16.safetensors` | `Comfy-Org/SeedVR2` (`a31b4bb015e3857e08f4172b5e4c2d5e373a1e38`) | `apache-2.0` | FP16 | `501,324,814` | `20678548f420d98d26f11442d3528f8b8c94e57ee046ef93dbb7633da8612ca1` | Downloaded & verified |
| **MiniMax H3** | DiT (video + audio) | `h3\diffusion_models\minimax_h3_fl2va_pruned_int8_convrot.safetensors` | `Comfy-Org/MiniMax-H3` (`7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e`) | MiniMax H3 Community License | INT8 ConvRot | `20,970,379,616` | `e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a` | Downloaded & verified |
| **MiniMax H3** | Text Encoder | `h3\text_encoders\qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | `Comfy-Org/MiniMax-H3` (`7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e`) | MiniMax H3 Community License | INT8 ConvRot | `27,141,342,152` | `bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923` | Downloaded & verified |
| **MiniMax H3** | Video VAE | `h3\vae\minimax_h3_video_vae_fp16.safetensors` | `Comfy-Org/MiniMax-H3` (`7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e`) | MiniMax H3 Community License | FP16 | `5,207,808,496` | `7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522` | Downloaded & verified |
| **MiniMax H3** | Audio VAE | `h3\vae\minimax_h3_audio_vae_fp32.safetensors` | `Comfy-Org/MiniMax-H3` (`7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e`) | MiniMax H3 Community License | FP32 | `605,254,808` | `8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48` | Downloaded & verified |
| **MiniMax H3** | Tokenizer | `crates/minimax_h3/assets/h3-tokenizer.json` *(in repo)* | `MiniMaxAI/MiniMax-H3` `FL2VA/tokenizer/tokenizer.json` | MiniMax H3 Community License | JSON | `7,032,403` | `a5d85b6dcc535e6b93115a9ef287e6132fdb5f30270da6218194ba742261173c7` | Bundled from official repository |

---

## 2. Direct Download URLs

- `https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8/resolve/main/flux-2-klein-4b-fp8.safetensors`
- `https://huggingface.co/Comfy-Org/MOSS-Image/resolve/main/diffusion_models/moss_image_sft_int8_convrot.safetensors`
- `https://huggingface.co/beycanai/Qwen-LM/resolve/main/Qwen3.5-9B-abliterated_int8_convrot.safetensors`
- `https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors`
- `https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors`
- `https://huggingface.co/beycanai/Qwen-LM/resolve/main/Qwen3-VL-8B-Instruct-abliterated_int8_convrot.safetensors`
- `https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/diffusion_models/seedvr2_7b_int8_convrot.safetensors`
- `https://huggingface.co/Comfy-Org/SeedVR2/resolve/main/vae/ema_vae_fp16.safetensors`
- `https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors`
- `https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors`
- `https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/vae/minimax_h3_video_vae_fp16.safetensors`
- `https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/7361244d1a5a44bb6d1b3e72b9b2fe3d7bba968e/vae/minimax_h3_audio_vae_fp32.safetensors`
