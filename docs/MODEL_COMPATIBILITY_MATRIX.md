# Artmancer AMD Vulkan Model Compatibility Matrix

**Hardware Baseline:** AMD Radeon RX 6800 (16 GiB VRAM, `gfx1030`, Windows x64, Adrenalin 26.8.1, Vulkan 1.4.315)  
**Backend:** `stable-diffusion.cpp` (`e41fd98b` + `ggml 26f3353c` + K01/K03/K04) via `crates/app/src/sd_ffi.rs`  
**Scope:** Text-to-image generation on `BackendKind::Vulkan` (`u03-sync-0.26.0`, Artmancer `0.26.0`). CUDA-only features (`LoRAs`, `Edit`, `Enhance prompt`, `Upscale`, `Variety`, `Krea 2 Prompt Boost`) are gated off on Vulkan with no silent fallbacks.

---

## 1. Model Family Support Matrix

| Model Family | Status on Vulkan | Required Components | `Precise` (`off`) | `Balanced` (`fp16`) | `Fast` (`flash`) | Edit / LoRA / Upscale / Batch |
|---|---|---|---|---|---|---|
| **Z-Image Turbo INT8** | **Supported (Reference)** | DiT: `z_image_turbo_int8_convrot.safetensors`<br>LLM: `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` *(GGUF required)*<br>VAE: `ae.safetensors` | **Supported** (Default, bit-exact) | **Supported** (opt-in) | **Supported** (opt-in; faster & lower VRAM on `1024²`) | Gated off (`false`) |
| **FLUX.2 Klein 9B INT8 ConvRot** | **Supported (C09)** | DiT: `flux-2-klein-9b-kv-int8-convrot.safetensors`<br>LLM: `qwen3-8b-heretic-v1.4_klein9b_int8_convrot.safetensors`<br>VAE: `flux2-vae.safetensors` | **Supported** (Default, bit-exact) | **Supported** (opt-in) | **Supported** (opt-in; faster & lower VRAM on `1024²`) | Gated off (`false`) |
| **Krea 2 Turbo FP8** | **Supported (C09)** | DiT: `krea2_turbo_fp8_scaled.safetensors`<br>LLM: `qwen3vl_4b_fp8_scaled.safetensors`<br>VAE: `qwen_image_vae.safetensors` | **Supported** (Default, bit-exact) | **Rejected** (FP16 score overflow, `4.23 dB` in T06/K06) | **Supported with Caution** (at `1024²` on 16 GiB RX 6800: `+11.06%` slower & `+701 MiB` VRAM in T05) | Gated off (`false`) |
| **MiniMax H3 Image Q4_K_M** | **SKIPPED** | — | Unsupported (loader/output-head incompatibility) | Unsupported | Unsupported | Unsupported |
| **MOSS-Image / Qwen 2.1 / Klein 4B** | **Unsupported on Vulkan** | — | Gated off (`BackendCapabilities::families`) | Gated off | Gated off | CUDA-only (`NOT_RUN`) |

---

## 2. Measured GUI Validation Results (C09, RX 6800 `Vulkan0`)

Measurements recorded in `Artmancer 0.26.0` GUI (`c09_gui_validate.ps1`, single continuous session per resolution, dedicated process Peak VRAM via Windows GPU Process Memory counter):

| Model | Resolution | Mode (`attn_type`) | GUI `done` Time | Peak Process VRAM | Notes |
|---|---|---|---:|---:|---|
| **Z-Image Turbo INT8** *(8 steps)* | `512×512` | `Precise` (`off`) | `16.6 s` | `8916.0 MiB` | Reference |
| **Z-Image Turbo INT8** *(8 steps)* | `512×512` | `Balanced` (`fp16`) | `12.9 s` | `9603.9 MiB` | Smoke PASS |
| **Z-Image Turbo INT8** *(8 steps)* | `512×512` | `Fast` (`flash`) | `13.4 s` | `8828.9 MiB` | Smoke PASS |
| **Z-Image Turbo INT8** *(8 steps)* | `1024×1024` | `Precise` (`off`) | `54.4 s` | `13014.4 MiB` | Reference |
| **FLUX.2 Klein 9B INT8** *(4 steps)* | `512×512` | `Precise` (`off`) | `132.6 s` *(cold cache)* | `12987.2 MiB` | Model switch reload from Z-Image |
| **FLUX.2 Klein 9B INT8** *(4 steps)* | `512×512` | `Balanced` (`fp16`) | `24.0 s` | `13571.3 MiB` | Smoke PASS |
| **FLUX.2 Klein 9B INT8** *(4 steps)* | `512×512` | `Fast` (`flash`) | `25.8 s` | `13249.8 MiB` | Smoke PASS |
| **FLUX.2 Klein 9B INT8** *(4 steps)* | `1024×1024` | `Precise` (`off`) | `81.0 s` | `13785.1 MiB` | Model switch reload from Z-Image |
| **Krea 2 Turbo FP8** *(8 steps)* | `512×512` | `Precise` (`off`) | `264.0 s` *(cold cache)* | `13743.2 MiB` | Model switch reload from Klein 9B |
| **Krea 2 Turbo FP8** *(8 steps)* | `512×512` | `Balanced` (`fp16`) | **Rejected** | — | Disabled in Settings; rejected by worker |
| **Krea 2 Turbo FP8** *(8 steps)* | `512×512` | `Fast` (`flash`) | `68.2 s` | `13749.2 MiB` | Smoke PASS |
| **Krea 2 Turbo FP8** *(8 steps)* | `1024×1024` | `Precise` (`off`) | `164.4 s` | `13455.3 MiB` | Model switch reload from Klein 9B |

*Note:* Cold OS file cache and host RAM weight eviction (`residency_reclaim`) on first load of `FLUX.2 Klein 9B` (`~18 GiB` total model weights) and `Krea 2 Turbo FP8` (`~17.8 GiB` total model weights) account for higher first-run durations (`132.6 s` / `264.0 s` at `512×512`) compared to warm cache runs.

---

## 3. Capability Gating Rules (No Silent Fallbacks)

- **Model family gating (`worker::backend_capabilities`):** Only `Family::ZImage`, `Family::Klein9`, and `Family::Krea2` are exposed on `BackendKind::Vulkan`. Unsupported families (`Moss`, `Qwen21`, `Klein4`) return `BackendError::Unsupported`.
- **Attention mode gating (`worker::attention_mode_supported`):**
  - `Balanced` (`fp16`) is explicitly rejected for `Family::Krea2` both in the Settings UI and in `Model::load`, preventing FP16 attention score overflow without silent fallback to `Precise`.
  - `Fast` (`flash`) displays a model-dependent performance warning in Settings (beneficial on Z-Image Turbo and FLUX.2 Klein 9B at `1024×1024`; slower and higher VRAM on Krea 2 Turbo FP8 at `1024×1024` on 16 GiB GPUs).
- **Controlled Context Reload:** Switching between models or attention modes drops the active `SdVulkanModel` (`sd_ctx_free`) before loading the new `sd_ctx_t`.
- **NVIDIA / CUDA Path:** `BackendKind::Cuda` remains unchanged (`NOT_RUN` on AMD-only host).
