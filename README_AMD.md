# Artmancer – Portable Windows-x64 AMD (Vulkan) Release

This is a portable **Windows-x64** build of Artmancer using the **Vulkan backend** (`stable-diffusion.cpp` @ `e41fd98b` + `ggml 26f3353c` + K01/K03/K04, `t06_jagertee`), with **no CUDA, Python, or ComfyUI dependencies**.

---

## 1. Hardware Compatibility & Validation Status

- **Primary Target Architecture:** **AMD RDNA2** (no hardware-side restriction to a single GPU model; device selection is resolved dynamically via `Vulkan0` and `sd_device_memory`).
- **Validated GPU:** Exclusively **AMD Radeon RX 6800 (16 GB VRAM, `gfx1030`, Device ID `0x73bf`)** on Windows x64 (`31.92 GiB` system RAM), AMD driver `26.8.1` (`32.0.21045.5002`), Vulkan `1.4.315`.
- **Community Testing Candidates (Untested):** **AMD Radeon RX 6700 (10 GB)** and **AMD Radeon RX 6700 XT (12 GB)** (and other RDNA2 GPUs).
- **NVIDIA Compatibility:** **`NOT_RUN`** (no NVIDIA hardware was available during this validation cycle; the `cuda` Cargo feature is disabled in this AMD release build).

### Known VRAM Requirements & Memory Notes (8–12 GB GPUs)
- On the validated RX 6800 (16 GB), `Z-Image Turbo` (`int8_convrot` + `Qwen3-4B Q4_K_M` + `ae.safetensors`) uses approximately **10.2–10.5 GiB** of dedicated VRAM via the Rust FFI pipeline (`512×512` and `1024×1024` peak; `Unload` frees VRAM down to `~798.8 MiB` / `~523.8 MiB`).
- **8–12 GB VRAM GPUs (e.g., RX 6700 10 GB, RX 6700 XT 12 GB, or 8 GB cards):**
  - Generating at `1024×1024` or running alongside other GPU-heavy applications may exceed dedicated VRAM, causing Windows (WDDM) to spill into shared system RAM (severe slowdown) or fail with out-of-memory / TDR errors.
  - Recommendation for 8–12 GB cards: start at `512×512`, close background GPU applications, and unload the model when idle.

---

## 2. System Requirements & Installation

- **OS:** Windows 10 or Windows 11 (64-bit)
- **GPU Driver:** Recent AMD Adrenalin driver with Vulkan 1.4 support (validated on `26.8.1` / `32.0.21045.5002`, which provides `vulkan-1.dll`).
- **Bundled Native Runtime:** `stable-diffusion.dll` and the MSVC C++ runtime DLLs (`msvcp140.dll`, `msvcp140_codecvt_ids.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`) are included alongside `artmancer.exe`. No separate Visual Studio, OpenMP, CUDA, Python, or ComfyUI installation is required.
- **Install:** Extract the release archive into any folder and launch `artmancer.exe`.

---

## 3. Model Installation (No Weights Bundled)

No model weights are bundled in this release. See [docs/MODEL_COMPATIBILITY_MATRIX.md](docs/MODEL_COMPATIBILITY_MATRIX.md) for the full compatibility matrix, measured runtimes, and VRAM profiles.

Supported Vulkan model families (`u03-sync-0.26.0`, C11 + C13):

1. **Z-Image Turbo INT8 & BF16** (`Apache-2.0`, reference):
   - Diffusion: `z_image_turbo_int8_convrot.safetensors` (`6,201,001,296 B`, SHA-256 `be517ebd47c912a5626a588e1aeea43e6be4a43c0cdcd2b48a2a780d9f358635`) or `z_image_turbo_bf16.safetensors` (`Precise` mode only)
   - Text Encoder / LLM: `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` (`2,497,281,120 B`) or `qwen_3_4b.safetensors` (`qwen_3_4b_fp8_mixed.safetensors` is **not** supported due to `[160, 4096, 1, 1]` `weight_scale` tensors)
   - VAE: `ae.safetensors` (`335,304,388 B`, SHA-256 `afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38`)
2. **FLUX.2 Klein 4B FP8** (T2I, Editing, Batch `1..4`):
   - Diffusion: `flux-2-klein-4b-fp8.safetensors`
   - Text Encoder / LLM: `qwen_3_4b.safetensors` or `Qwen3-4B-Instruct-2507-Q4_K_M.gguf`
   - VAE: `flux2-vae.safetensors`
3. **FLUX.2 Klein 9B INT8 ConvRot** (T2I, Editing, LoRA, Batch `1..4`):
   - Diffusion: `flux-2-klein-9b-kv-int8-convrot.safetensors` (`Sandman_Overlock` is `OUT_OF_SCOPE`)
   - Text Encoder / LLM: `qwen3-8b-heretic-v1.4_klein9b_int8_convrot.safetensors`
   - VAE: `flux2-vae.safetensors`
4. **Krea 2 Turbo FP8** (T2I, LoRA, Edit LoRA-assisted Editing):
   - Diffusion: `krea2_turbo_fp8_scaled.safetensors`
   - Text Encoder / LLM: `qwen3vl_4b_fp8_scaled.safetensors`
   - VAE: `qwen_image_vae.safetensors`
5. **Qwen Image 2.1 Turbo** (T2I, Editing):
   - Diffusion: `qwen_image_2.1_turbo_int8_convrot.safetensors`
   - Text Encoder / LLM: `Qwen3-VL-8B-Instruct-abliterated_int8_convrot.safetensors` (or `qwen3vl_8b_int8_convrot.safetensors`)
   - VAE: `qwen_image_2.1_vae_bf16.safetensors`
6. **Qwen Image Edit 2511** (T2I, Editing; `Precise` mode only):
   - Diffusion: `qwen_image_edit_2511_lightning_4step_int8_convrot.safetensors`
   - Text Encoder / LLM: `qwen_2.5_vl_7b_huihui_abliterated_int8_convrot.safetensors`
   - VAE: `qwen_image_vae.safetensors`
7. **MOSS-Image SFT** (T2I; uses `crates/krea2/assets/qwen35-tokenizer.json`):
   - Diffusion: `moss_image_sft_int8_convrot.safetensors`
   - Text Encoder / LLM: `Qwen3.5-9B-abliterated_int8_convrot.safetensors` (or `qwen3.5_9b_int8_convrot.safetensors`)
   - VAE: `flux2-vae.safetensors`
8. **SeedVR2 7B / 7B sharp** (Upscaling via DGL C-API; `512→1024` & `1024→2048`):
   - Diffusion: `seedvr2_7b_int8_convrot.safetensors`
   - VAE: `ema_vae_fp16.safetensors`
9. **Out of Scope (`OUT_OF_SCOPE`):** `MiniMax H3 Image Q4_K_M` and `Sandman_Overlock` are outside the AMD integration scope.

---

## 4. Supported Features & Backend Options

- **Backend Selector (UI):** `Auto` (selects `Vulkan` since CUDA is not compiled in), `Vulkan` (active), and `CUDA` (disabled / unavailable in this build).
- **Attention Mode Selector (UI, Vulkan only):** Mutually exclusive native attention modes (`Settings -> Folders -> Attention Mode`, persisted in `settings.json`, default `Precise`):
  - **`Precise` (Default, `off`):** K01 fused `SCALE` with FP32 attention scores and no Flash Attention. Bit-exact reference output with highest VRAM usage.
  - **`Balanced` (`fp16`):** K01 + K03 FP16 attention scores. Lower VRAM and often faster, with small numerical differences from `Precise`. Automatically rejected on incompatible models (such as Krea 2 FP8 due to FP16 score overflow).
  - **`Fast` (`flash`):** K01 + K04 Wave32 scalar Flash Attention. Substantially lower VRAM on large images (`1024×1024`), with moderate numerical differences from `Precise`. Speed and VRAM impact depend on the model and resolution (not always the fastest mode, especially at `512×512`).
- **Supported Features:**
  - Text-to-image generation with **Z-Image Turbo (INT8 / BF16)**, **FLUX.2 Klein 4B**, **FLUX.2 Klein 9B**, **Krea 2 Turbo FP8**, **Qwen Image 2.1 Turbo**, **Qwen Image Edit 2511**, and **MOSS-Image SFT**
  - Native image editing (`ref_images`, without painted masks) for **FLUX.2 Klein 4B**, **FLUX.2 Klein 9B**, **Qwen Image 2.1 Turbo**, **Qwen Image Edit 2511**, and **Krea 2** (with Edit LoRA) in `Precise` mode
  - Native LoRA application (`sd_opt_set_loras`) for **FLUX.2 Klein 9B** and **Krea 2** in `Precise` mode
  - Multi-image batch generation (`1..4` via `batch_count`) for **FLUX.2 Klein 4B** and **FLUX.2 Klein 9B** in `Precise` mode
  - **SeedVR2 7B** image upscaling (`2×` / `512→1024` end-to-end and `1024→2048` post-generation) via native Vulkan DGL C-API, with controlled generator context release before upscaling
  - Controlled context unload/reload on model or attention mode switches
  - Live step progress and responsive UI during generation and upscaling
  - In-flight cancellation (`STOP` / `sd_cancel_generation` / `sd_dgl_ctx_cancel`)
  - Explicit VRAM model unloading (`Unload model`)
  - Resolution guard via `sizes::MAX_PIXELS` (`2368 × 1776`)
  - *Gated off on Vulkan (no silent fallbacks):* Painted/masked editing, Enhance prompt, Variety, and Krea 2 Prompt Boost.

---

## 5. Known Limitations & Release Notes

This release ships the `e41fd98b` + `ggml 26f3353c` Vulkan backend with K01/K03/K04 (`scripts/patches/k06_sd_modes.patch` and `scripts/patches/k06_ggml_combined.patch`):

- **SeedVR2 Large Upscaling Memory Intensive:** `SeedVR2 7B` upscaling at large output resolutions (e.g., `1024→2048`) is memory-intensive and can require substantial host commit / pagefile headroom (`~49 GiB` peak commit / `~26 GiB` working set measured at `2048×2048`). Artmancer checks available physical RAM, process working set, and commit headroom before starting SeedVR2 and warns or rejects cleanly when the host memory budget is insufficient.
- **Measured Runtimes on RX 6800 (`Vulkan0`, 8 steps, `euler`, `cfg=1.0`, Z-Image Turbo):**
  - `512×512`: `24.70 s` cold median / `21.70 s` warm median (V06)
  - `768×768`: `81.32 s` (`sd-cli`, C06)
  - `1024×1024`: `180.44 s`–`181.72 s` (~`20.9 s/it`, V06/C06)
- **Bottleneck Analysis (C06 / C06b):**
  - DiT sampling accounts for `82.2%–94.4%` of generation time and scales by `8.17×` from `512×512` to `1024×1024` due to quadratic attention token scaling (`1056 → 4128` tokens).
  - Primary GPU hotspots in `stable-diffusion.cpp` / `ggml-vulkan`: `SOFT_MAX` (`95.58×` scaling from `DATA_CACHE_SIZE=16` register cache overflow in `soft_max.comp`), a separate `SCALE` pass (`28.8%` of logged GPU time), and `FP32` attention GEMMs (`35.5%`).
  - **Vulkan Flash Attention** (`--attn-type flash`) remains disabled by default on RDNA2 (`matrix cores: none`) because the scalar `FA_SCALAR` shader causes VGPR spilling (`236 VGPRs`, `736 B` scratch, `12.5%` occupancy) and runs `~2×–4×` slower.

---

## 6. Reproducible Build & Benchmark (From Source)

Prerequisites: Rust toolchain (`1.87+`), Visual Studio Build Tools (x64 C++), CMake, Ninja, Vulkan SDK (`1.4.370.0`), and the pinned `stable-diffusion.cpp` (`43c763e8e1ea88b6fa50a0fa32d420c58ae027ff`) checkout.

- **Build & Stage Portable Release:**
  ```powershell
  pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/build_amd.ps1 -StageDir .\dist-amd
  ```
- **Run Controlled FFI Benchmark:**
  ```powershell
  pwsh -NoProfile -ExecutionPolicy Bypass -File scripts/benchmark_amd.ps1
  ```

---

## 7. Troubleshooting

- **Missing DLL error on startup (`stable-diffusion.dll` or `msvcp140.dll`):** Ensure all DLLs from the release archive remain in the same directory as `artmancer.exe`.
- **No Vulkan device found:** Update your AMD Adrenalin driver and verify `vulkaninfo` lists a `Vulkan0` GPU device.
- **Model load failure:** Verify `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` (not `qwen_3_4b_fp8_mixed.safetensors`) is present and check all three model SHA-256 checksums.
