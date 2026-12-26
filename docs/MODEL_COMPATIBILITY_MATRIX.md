# Artmancer AMD Vulkan Model Compatibility Matrix

**Hardware Baseline:** AMD Radeon RX 6800 (16 GiB VRAM, `gfx1030`, Windows x64, Adrenalin 26.8.1, Vulkan 1.4.315)  
**Backend:** `stable-diffusion.cpp` (`e41fd98b` + `ggml 26f3353c` + K01/K03/K04, `t06_jagertee`) via `crates/app/src/sd_ffi.rs`  
**Upstream Reference:** Artmancer `v0.26.0` (`5bebf2c`)  
**Scope:** Full model & feature compatibility audit (`C10`–`C12`) and Artmancer `u03-sync-0.26.0` Vulkan integration (`C11` + `C13`) on AMD Radeon RX 6800 (`Vulkan0`).

---

## 1. Comprehensive Model & Feature Matrix (Artmancer 0.26.0 vs. Native SD-cpp / Vulkan)

| Model Family / Variant | Artmancer 0.26.0 Functions (T2I / Edit / Batch / LoRA / Upscale) | Native SD-cpp Support (`e41fd98b` + K01/K03/K04) | Validated Components (`<models_dir>`) | Measured Peak VRAM (RX 6800) | Integration Effort | Status | C11 Recommendation |
|---|---|---|---|---:|---|---|---|
| **Z-Image Turbo INT8** (`z_image_turbo_int8_convrot`) | T2I: Yes<br>Edit: No<br>Batch: No (1/job)<br>LoRA: Yes (`ZImageLora`)<br>Upscale: SeedVR2 | **Full (`VERSION_Z_IMAGE`)**<br>Quant: INT8 ConvRot<br>Enc: `Qwen3-4B` **GGUF** (`qwen_3_4b_fp8_mixed.safetensors` unsupported)<br>VAE: `ae.safetensors` | **Present:** DiT, `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`, `ae.safetensors` | `8,828.9–9,603.9 MiB` (`512²` GUI)<br>`13,014.4 MiB` (`1024²` GUI) | Done (C04–C09) | **PASS** | Keep as reference; optionally enable LoRA (`ZImageLora`) via `sd_ffi.rs`. |
| **Z-Image Turbo BF16** (`z_image_turbo_bf16`) | Same as Z-Image Turbo INT8 | **Full (`VERSION_Z_IMAGE`)**<br>Quant: BF16<br>Enc: `qwen_3_4b.safetensors` (BF16) or GGUF<br>VAE: `ae.safetensors` | **Present:** `z_image_turbo_bf16.safetensors` (12.3 GB), `qwen_3_4b.safetensors` (8.04 GB), `ae.safetensors` | `12,103.8 MiB` (C10 native)<br>`13,090.9 MiB` (C11 `512²` GUI, `24.57 s`) | Integrated (C11, `Precise` only) | **PASS** | Validated in C11 GUI (`Precise` required; `fp8_mixed` encoder remains blocked). |
| **FLUX.2 Klein 9B INT8 ConvRot** (`flux-2-klein-9b-kv-int8-convrot`) | T2I: Yes<br>Edit: Native (`≤10` imgs + mask)<br>Batch: No (1/job)<br>LoRA: Yes (`Klein9Lora`)<br>Upscale: SeedVR2 | **Full (`VERSION_FLUX2_KLEIN`)**<br>Quant: INT8 ConvRot, BF16<br>Enc: `qwen3-8b` INT8 ConvRot<br>VAE: `flux2-vae.safetensors`<br>Edit (`-r`), LoRA (`merge`), Batch (`-b`) | **Present:** DiT, `qwen3-8b-heretic-v1.4_klein9b_int8_convrot.safetensors`, `flux2-vae.safetensors`, `klein_9B_Turbo_r128.safetensors` | `12,987.2–13,785.1 MiB` (C09 T2I)<br>`13,936.8 MiB` (C11 Edit `512²`, `78.02 s`)<br>`13,594.4 MiB` (C11 LoRA `512²`, `52.74 s`)<br>`13,657.2 MiB` (C11 Batch2 `512²`, `37.78 s`) | Integrated (C09 T2I + C11 Edit/LoRA/Batch `1..4`) | **PASS** | T2I supports `Precise`/`Balanced`/`Fast`; Edit/LoRA/Batch require `Precise`. |
| **FLUX.2 Klein 9B BF16** (`Sandman_Overlock`) | *Out of scope* | **Full (`VERSION_FLUX2_KLEIN`)**<br>Quant: BF16 | **Present:** `Sandman_Overlock.safetensors` (18.16 GB) | `13,605.8 MiB` (C10 native `512²`) | **Out of Scope** (C11/C13) | **OUT_OF_SCOPE** | Explicitly out of scope for Artmancer AMD integration; no further integration attempts. |
| **Krea 2 Turbo FP8** (`krea2_turbo_fp8_scaled`) | T2I: Yes<br>Edit: Via Edit LoRA (`≤2` imgs + mask)<br>Batch: No (1/job)<br>LoRA: Yes (`Lora`)<br>Upscale: SeedVR2 | **Partial (`VERSION_KREA2`)**<br>Quant: FP8 scaled, INT8 ConvRot<br>Enc: `qwen3vl_4b_fp8_scaled.safetensors`<br>VAE: `qwen_image_vae.safetensors`<br>Modes: `Precise` PASS, `Balanced` **FAIL** (4.23 dB overflow), `Fast` caution<br>Edit (`-r`) + LoRA (`forward`) PASS | **Present:** DiT, `qwen3vl_4b_fp8_scaled.safetensors`, `qwen_image_vae.safetensors`, `krea2_identity_edit_v2.safetensors` | `13,743.2 MiB` (`512²` T2I)<br>`13,455.3 MiB` (`1024²` T2I)<br>`13,739.7 MiB` (C11 Edit+LoRA `512²`, `190.49 s`) | Integrated (C09 T2I + C11 Edit+LoRA) | **PASS** *(Balanced: FAIL)* | `Balanced` rejected; Edit+LoRA requires `Precise`. |
| **Qwen Image Edit 2511 (1.0)** (`qwen_image_edit_2511_lightning_4step_int8_convrot`) | *Added in C11 (`Family::QwenEdit2511`)* (T2I + Edit) | **Full (`VERSION_QWEN_IMAGE`)**<br>Quant: INT8 ConvRot<br>Enc: `qwen_2.5_vl_7b` INT8 ConvRot<br>VAE: `qwen_image_vae.safetensors`<br>T2I & Edit (`-r`) PASS | **Present:** DiT (20.5 GB), `qwen_2.5_vl_7b_huihui_abliterated_int8_convrot.safetensors`, `qwen_image_vae.safetensors` | `13,733.1 MiB` (C11 T2I `512²`, `30.88 s`)<br>`13,750.8 MiB` (C11 Edit `512²`, `64.34 s`) | Integrated (C11, `Precise` only) | **PASS** | T2I + Edit enabled on Vulkan (`Precise` only); LoRA/Batch gated off. |
| **Qwen Image 2.1 Turbo** (`Family::Qwen21`) | T2I: Yes<br>Edit: Native (`≤10` imgs + mask)<br>Batch: No (1/job)<br>LoRA: Gated off (`C13`)<br>Upscale: SeedVR2 | **Full (`VERSION_QWEN_IMAGE_2_1`)**<br>Quant: INT8 ConvRot, BF16<br>Enc: `Qwen3-VL-8B` (incl. abliterated INT8 ConvRot)<br>VAE: `qwen_image_2.1_vae_bf16.safetensors` | **Present (C12):** `qwen_image_2.1_turbo_int8_convrot.safetensors`, `Qwen3-VL-8B-Instruct-abliterated_int8_convrot.safetensors`, `qwen_image_2.1_vae_bf16.safetensors` | `8,223.0–11,698.2 MiB` (C12 native)<br>`13,550.1 MiB` (C13 T2I `512²` GUI, `23.85 s`)<br>`13,103.0 MiB` (C13 Edit `512²` GUI, `52.08 s`) | Integrated (C13) | **PASS** | T2I + Edit integrated (`Precise`/`Balanced`/`Fast` supported; Edit requires `Precise`); RGBA VAE output converted to RGB. |
| **MOSS-Image** (`Family::Moss`) | T2I: Yes (CFG)<br>Edit: No<br>Batch: No (1/job)<br>LoRA: Gated off (`C13`)<br>Upscale: SeedVR2 | **Full (`VERSION_MOSS_IMAGE`)**<br>Quant: INT8 ConvRot<br>Enc: `Qwen3.5-9B` (incl. abliterated INT8 ConvRot) + `qwen35-tokenizer.json`<br>VAE: `flux2-vae.safetensors` | **Present (C12):** `moss_image_sft_int8_convrot.safetensors`, `Qwen3.5-9B-abliterated_int8_convrot.safetensors`, `flux2-vae.safetensors` *(reused)* | `6,665.9–8,828.7 MiB` (C12 native)<br>`12,464.8 MiB` (C13 T2I `512²` GUI, `120.74 s`) | Integrated (C13) | **PASS** | T2I integrated (`50` steps, CFG `3.0`, `Precise`/`Balanced`/`Fast` supported); resolves `qwen35-tokenizer.json`. |
| **FLUX.2 Klein 4B** (`Family::Klein4`) | T2I: Yes<br>Edit: Native (`≤10` imgs + mask)<br>Batch: Yes (`1..4`)<br>LoRA: Gated off (`C13`)<br>Upscale: SeedVR2 | **Full (`VERSION_FLUX2_KLEIN`)**<br>Quant: FP8, BF16<br>Enc: `Qwen3-4B`<br>VAE: `flux2-vae.safetensors` | **Present (C12):** `flux-2-klein-4b-fp8.safetensors`, `qwen_3_4b.safetensors` *(reused)*, `flux2-vae.safetensors` *(reused)* | `5,969.2–10,841.0 MiB` (C12 native)<br>`11,019.5 MiB` (C13 T2I `512²` GUI, `15.60 s`)<br>`13,820.7 MiB` (C13 Edit `512²`, `28.76 s`)<br>`11,116.7 MiB` (C13 Batch2 `512²`, `18.38 s`) | Integrated (C13) | **PASS** | T2I, Edit, Batch integrated (`Precise`/`Balanced`/`Fast` T2I; Edit/Batch require `Precise`). |
| **SeedVR2 7B / 7B sharp** (`Part::Upscaler`) | Upscale (`Job::Upscale` & post-gen E2E) | **DGL (`VERSION_SEEDVR2`)**<br>Quant: INT8 ConvRot, FP16<br>VAE: `ema_vae_fp16.safetensors` *(requires DGL workflow)* | **Present (C12):** `seedvr2_7b_int8_convrot.safetensors`, `ema_vae_fp16.safetensors` | `8,712.2–11,510.6 MiB` (C12 native DGL)<br>`12,354.5 MiB` (C13 E2E `512²→1024²`, `85.51 s`)<br>`11,912.5 MiB` (C13 `1024²→2048²`, `210.08 s`) | Integrated (C13) | **PASS** | Integrated via `SdVulkanUpscaler` DGL C-API; unloads generator context before upscaling; `2048²` requires high host RAM (`~26.2 GiB` RSS). |
| **MiniMax H3 Image Q4_K_M** | *Not in 0.26.0* | **Incomplete** (`MiniMax-H3-Image-Pruned-Q4_K_M.gguf` loader/output-head incompatibility in K05) | **Present:** `MiniMax-H3-Image-Pruned-Q4_K_M.gguf`, `minimax_h3_image_vae_fp16.safetensors` | — | **Out of Scope** | **OUT_OF_SCOPE** | Out of scope for Artmancer AMD; no further integration attempts. |
| **Enhance Prompt** (`Qwen3.5-4B / 9B`) | Text-only / VLM prompt rewriting (`Job::Enhance`) | **Not in `sd-cli` image gen** (LLM text generation) | **Missing:** `qwen3.5_4b` / `qwen3.5_9b` | — | High (needs Candle CPU/Vulkan or `llama.cpp`) | **NOT_RUN** | Keep gated off on Vulkan in C11. |

---

## 2. Feature Breakdown (Artmancer 0.26.0 vs. Native SD-cpp)

- **Text-to-Image:** Supported in both Artmancer 0.26.0 and `sd.cpp` across all 6 families (`Krea2`, `ZImage`, `Qwen21`, `Moss`, `Klein4`, `Klein9`).
- **Editing:**
  - *Artmancer 0.26.0:* Native for `Qwen21`, `Klein4`, `Klein9` (`≤10` images + painted mask); LoRA-assisted for `Krea2` (`edits_with`, `≤2` images + painted mask); not supported for `ZImage` or `Moss`.
  - *Native `sd.cpp`:* Supported via `-r <ref_image>` (`ref_images` in `sd_img_gen_opt`). Verified in C10 for `Qwen Image Edit 2511`, `FLUX.2 Klein 9B`, and `Krea 2 Turbo FP8 + krea2_identity_edit_v2` (all `512×512`, `exit=0`).
- **Batch Generation:** measured with the pull request's own batch line. Artmancer now makes several images one after another, for every model, and doesn't use `batch_count`.
  - *Artmancer 0.26.0:* Not present (`Order` generates 1 image per job).
  - *Native `sd.cpp`:* Supported via `-b <count>` (`batch_count`). Verified in C10 on `FLUX.2 Klein 9B INT8 ConvRot` (`-b 2`, `38.59 s`, `13,512.7 MiB`, 2 PNGs).
- **LoRA:**
  - *Artmancer 0.26.0:* Supported on all 6 families (`Family::lora()`).
  - *Native `sd.cpp`:* Supported via `--lora-model-dir` + `<lora:name:strength>` (`merge` or `forward` mode). Verified in C10 on `FLUX.2 Klein 9B` (`242/242` tensors merged, `32.08 s`, `13,464.2 MiB`) and `Krea 2 Turbo FP8` (`768/768` tensors forward, `65.15 s`, `13,620.3 MiB`).
- **Upscaling:**
  - *Artmancer 0.26.0:* `SeedVR2 7B` / `7B sharp` + `ema_vae_fp16.safetensors` (`crates/seedvr2`).
  - *Native `sd.cpp`:* `VERSION_SEEDVR2` and ESRGAN (`--upscale-model`) exist in `sd.cpp`, but SeedVR2 weights are missing locally (`NOT_RUN`).

---

## 3. Measured Native Smoke Tests (C10, RX 6800 `Vulkan0`, `512×512`, 4 steps, `t06_jagertee\bin\sd-cli.exe`)

| Test ID | Model / Feature | Wall Time | Peak Process VRAM | Output PNG(s) | Status |
|---|---|---:|---:|---|---|
| `qwen_edit_2511_t2i` | Qwen Image Edit 2511 INT8 ConvRot (T2I) | `28.93 s` | `13,629.4 MiB` | `469,599 B` | **PASS** |
| `qwen_edit_2511_edit` | Qwen Image Edit 2511 INT8 ConvRot (Edit `-r`) | `37.71 s` | `13,635.9 MiB` | `428,029 B` | **PASS** |
| `z_image_turbo_bf16` | Z-Image Turbo BF16 + `qwen_3_4b.safetensors` | `22.80 s` | `12,103.8 MiB` | `483,086 B` | **PASS** |
| `klein9_sandman_overlock` | FLUX.2 Klein 9B BF16 (`Sandman_Overlock`) | `33.42 s` | `13,605.8 MiB` | `466,745 B` | **PASS** |
| `klein9_edit` | FLUX.2 Klein 9B INT8 ConvRot (Edit `-r`) | `36.04 s` | `11,015.8 MiB` | `456,140 B` | **PASS** |
| `klein9_lora` | FLUX.2 Klein 9B INT8 ConvRot + `klein_9B_Turbo_r128` LoRA | `32.08 s` | `13,464.2 MiB` | `643,457 B` | **PASS** |
| `klein9_batch2` | FLUX.2 Klein 9B INT8 ConvRot (Batch `-b 2`) | `38.59 s` | `13,512.7 MiB` | `575,709 B` + `547,868 B` | **PASS** |
| `krea2_edit_lora` | Krea 2 Turbo FP8 + `krea2_identity_edit_v2` LoRA + Edit `-r` | `65.15 s` | `13,620.3 MiB` | `423,890 B` | **PASS** |

*Note:* Previously validated models (`Z-Image Turbo INT8`, `FLUX.2 Klein 9B INT8 ConvRot` T2I, `Krea 2 Turbo FP8` T2I) were not re-tested in C10.

---

## 4. Capability Gating Rules (C11 + C13)

- **Model family gating (`worker::backend_capabilities`):** Exposes `Family::ZImage`, `Family::Klein4`, `Family::Klein9`, `Family::Krea2`, `Family::Qwen21`, `Family::QwenEdit2511`, and `Family::Moss` on `BackendKind::Vulkan`, with `upscale: true` (`SeedVR2` via DGL C-API). `MiniMax H3` and `Sandman_Overlock` are `OUT_OF_SCOPE`.
- **Per-family feature gating (`family_supports_edit`, `family_supports_lora`):**
  - `ZImage`: T2I only (allows GGUF and BF16 `qwen_3_4b.safetensors`; rejects `fp8_mixed`).
  - `Klein4`: T2I, Editing (`ref_images`), and Batch (`1..4` via `batch_count`); LoRA gated off.
  - `Klein9`: T2I, Editing (`ref_images`), LoRA (`sd_opt_set_loras`), and Batch (`1..4` via `batch_count`).
  - `Krea2`: T2I, LoRA, and Edit LoRA-assisted Editing (`ref_images`).
  - `Qwen21`: T2I and Editing (`ref_images`); LoRA/Batch gated off.
  - `QwenEdit2511`: T2I and Editing (`ref_images`); LoRA/Batch gated off.
  - `Moss`: T2I only (with `qwen35-tokenizer.json`); Edit/LoRA/Batch gated off.
- **Attention mode gating (`worker::attention_mode_supported` & `worker::make`):**
  - `Precise` is the default. `Balanced`/`Fast` are enabled for validated combinations (`ZImage` GGUF, `Klein4`, `Klein9`, `Qwen21`, `Moss`, `SeedVR2`, and `Krea2` `Fast`).
  - `QwenEdit2511`, `ZImage` BF16, and all Edit/LoRA/Batch jobs require `AttentionMode::Precise` (no silent fallbacks).
  - `Krea2` rejects `Balanced` (`fp16` overflow).
  - Painted/masked inpainting (`renew.is_some()`) is rejected on Vulkan.
