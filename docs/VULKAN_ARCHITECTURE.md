# Vulkan Backend Architecture (Developer Notes)

## 1. Overview
Artmancer's AMD/Vulkan support compiles `crates/app` with `--features vulkan` (and without `cuda`), routing image generation and SeedVR2 upscaling through `stable-diffusion.cpp` (`e41fd98b` + `ggml 26f3353c` + K01/K03/K04, `t06_jagertee`) via a minimal C-ABI FFI layer. No CUDA, Python, or ComfyUI runtime is required.

## 2. Backend Abstraction (`crates/app/src/worker.rs`)
- `BackendKind` (`Cuda`, `Vulkan`), `BackendChoice` (`Auto`, `Cuda`, `Vulkan`), `AttentionMode` (`Precise`, `Balanced`, `Fast`), `BackendCapabilities`, and `BackendDevice` isolate GPU-specific logic from the UI and job queue.
- `backend_capabilities(BackendKind::Vulkan)` exposes `families: &[Family::ZImage, Family::Klein4, Family::Klein9, Family::Krea2, Family::Qwen21, Family::QwenEdit2511, Family::Moss]` with `loras: true`, `edit: true`, `upscale: true`, and `enhance`/`variety` disabled (`false`). Per-family gating (`family_supports_edit`, `family_supports_lora`, `family_supports_batch`) enables Editing for `Klein4`/`Klein9`/`Krea2`/`Qwen21`/`QwenEdit2511`, LoRA for `Klein9`/`Krea2`, and Batch (`1..4`) for `Klein4`/`Klein9`. CUDA-only UI features such as `boosts()` for Krea 2 and `CUDA_FAMILIES` remain isolated to `BackendKind::Cuda`.
- `resolve_backend_with()` probes available backends (`probe_cuda()`, `probe_vulkan()`). In `vulkan`-only builds, `Auto` resolves to `Vulkan` (`Vulkan0`), while `Cuda` reports unavailable.
- `attention_mode_supported()` enforces family support (`backend_capabilities(BackendKind::Vulkan).families`), rejects `Balanced` on `Family::Krea2` (FP16 score overflow), restricts `Family::QwenEdit2511` to `Precise`, and delegates hardware/backend capability checks to `sd_ffi::attn_type_supported()`. `make()` also enforces `Precise` for `ZImage` BF16 and any Edit/LoRA/Batch job on Vulkan without silent fallbacks.
- `BackendDevice::memory_note()` queries `sd_ffi::device_memory(device_name)` dynamically via Vulkan device memory properties without hardcoded GPU or VRAM assumptions.
- `make()` triggers a controlled context reload (`*model = None` -> `sd_ctx_free`, plus `upscaler.unload_vulkan()` -> `sd_dgl_ctx_free` -> `Model::load`) whenever the selected model files or `AttentionMode` change on Vulkan. Before running SeedVR2 upscaling (both end-to-end in `make()` and standalone in `Job::Upscale`), the active `Model::SdVulkan` context is unloaded and dropped so generator VRAM/RAM is released prior to SeedVR2 loading.
- `Job::Unload` calls `sd.unload()` and `upscaler.unload_vulkan()`, dropping both `Model::SdVulkan` (`sd_ctx_t`) and `SdVulkanUpscaler` (`sd_dgl_ctx_t`).
- See [MODEL_COMPATIBILITY_MATRIX.md](MODEL_COMPATIBILITY_MATRIX.md) for per-model component requirements and measured RX 6800 metrics.

## 3. C-API & Rust FFI (`crates/app/src/sd_ffi.rs`)
- Links dynamically against `stable-diffusion.lib` / `stable-diffusion.dll` (configured in `crates/app/build.rs`, overridable via `SD_CPP_BUILD_DIR`, e.g. `t06_jagertee`).
- Key C-API entry points used from `include/stable-diffusion.h`:
  - `sd_list_devices` / `sd_device_memory` (device enumeration and VRAM reporting)
  - `sd_attn_type_supported` (per-backend capability query for `"off"`, `"fp16"`, `"flash"`)
  - `sd_ctx_create` / `sd_ctx_free` (model context lifecycle for `ZImage`, `Klein4`, `Klein9`, `Krea2`, `Qwen21`, `QwenEdit2511`, and `Moss` diffusion model + LLM text encoder + VAE, with `attn_type` and optional `tokenizer` for `Moss` via `qwen35-tokenizer.json`)
  - `sd_opt_set_loras` / `sd_opt_set_tensors` / `sd_tensor_create` / `sd_tensor_free` (LoRA binding and `ref_images` RGB `[3, W, H]` tensor passing)
  - `sd_generate_image` (image synthesis, including `batch_count`, multi-image `sd_result_get_image_count` extraction, and `[4, W, H]` RGBA-to-RGB conversion for `Qwen21`)
  - `sd_dgl_ctx_create` / `sd_dgl_ctx_free` / `sd_dgl_ctx_unload_models` / `sd_dgl_run` / `sd_dgl_ctx_cancel` (`SdVulkanUpscaler` executing the `SeedVR2 7B` DGL upscaling graph on `Vulkan0` with in-memory `SD_DGL_INPUT_TENSOR` input/output)
  - `sd_ctx_set_progress_callback` / `sd_dgl_ctx_set_progress_callback` / `sd_cancel_generation` (step progress and cancellation)

## 4. Native Dependencies
- `artmancer.exe` links `stable-diffusion.dll` (MIT, `stable-diffusion.cpp` + `ggml`).
- `stable-diffusion.dll` depends on:
  - `vulkan-1.dll` (system/driver Vulkan ICD loader)
  - `msvcp140.dll`, `msvcp140_codecvt_ids.dll`, `vcruntime140.dll`, `vcruntime140_1.dll` (MSVC C++ runtime, staged app-locally in the portable release; OpenMP is disabled via `-DGGML_OPENMP=OFF`)
  - Standard Windows system DLLs (`KERNEL32.dll`, `ADVAPI32.dll`, UCRT).
