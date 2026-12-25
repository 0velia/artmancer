# Vulkan Backend Architecture (Developer Notes)

## 1. Overview
Artmancer's AMD/Vulkan support compiles `crates/app` with `--features vulkan` (and without `cuda`), routing image generation through `stable-diffusion.cpp` (`43c763e8e1ea88b6fa50a0fa32d420c58ae027ff`) via a minimal C-ABI FFI layer. No CUDA, Python, or ComfyUI runtime is required.

## 2. Backend Abstraction (`crates/app/src/worker.rs`)
- `BackendKind` (`Cuda`, `Vulkan`), `BackendChoice` (`Auto`, `Cuda`, `Vulkan`), `AttentionMode` (`Precise`, `Balanced`, `Fast`), `BackendCapabilities`, and `BackendDevice` isolate GPU-specific logic from the UI and job queue.
- `backend_capabilities(BackendKind::Vulkan)` exposes `families: &[Family::ZImage, Family::Klein9, Family::Krea2, Family::QwenEdit2511]` with `loras: true`, `edit: true`, and `enhance`/`upscale`/`variety` disabled (`false`). Per-family gating (`family_supports_edit`, `family_supports_lora`, `family_supports_batch`) restricts Editing to `Klein9`/`Krea2`/`QwenEdit2511`, LoRA to `Klein9`/`Krea2`, and Batch (`1..4`) to `Klein9`. CUDA-only UI features such as `boosts()` for Krea 2 and `CUDA_FAMILIES` remain isolated to `BackendKind::Cuda`.
- `resolve_backend_with()` probes available backends (`probe_cuda()`, `probe_vulkan()`). In `vulkan`-only builds, `Auto` resolves to `Vulkan` (`Vulkan0`), while `Cuda` reports unavailable.
- `attention_mode_supported()` enforces family support (`backend_capabilities(BackendKind::Vulkan).families`), rejects `Balanced` on `Family::Krea2` (FP16 score overflow), restricts `Family::QwenEdit2511` to `Precise`, and delegates hardware/backend capability checks to `sd_ffi::attn_type_supported()`. `make()` also enforces `Precise` for `ZImage` BF16 and any Edit/LoRA/Batch job on Vulkan without silent fallbacks.
- `BackendDevice::memory_note()` queries `sd_ffi::device_memory(device_name)` dynamically via Vulkan device memory properties without hardcoded GPU or VRAM assumptions.
- `make()` triggers a controlled context reload (`*model = None` -> `sd_ctx_free` -> `Model::load`) whenever the selected model files (`*m.files() != files`) or `AttentionMode` change on Vulkan, because model weights and `attn_type` are bound at `sd_ctx_create` time.
- `Job::Unload` calls `sd.unload()` and drops the active `Model::SdVulkan` instance, freeing `sd_ctx_t` via `Drop`.
- See [MODEL_COMPATIBILITY_MATRIX.md](MODEL_COMPATIBILITY_MATRIX.md) for per-model component requirements and measured RX 6800 metrics.

## 3. C-API & Rust FFI (`crates/app/src/sd_ffi.rs`)
- Links dynamically against `stable-diffusion.lib` / `stable-diffusion.dll` (configured in `crates/app/build.rs`, overridable via `SD_CPP_BUILD_DIR`, e.g. `t06_jagertee`).
- Key C-API entry points used from `include/stable-diffusion.h`:
  - `sd_list_devices` / `sd_device_memory` (device enumeration and VRAM reporting)
  - `sd_attn_type_supported` (per-backend capability query for `"off"`, `"fp16"`, `"flash"`)
  - `sd_ctx_create` / `sd_ctx_free` (model context lifecycle for `ZImage`, `Klein9`, `Krea2`, and `QwenEdit2511` diffusion model + LLM text encoder + VAE, with `attn_type` context option)
  - `sd_opt_set_loras` / `sd_opt_set_tensors` / `sd_tensor_create` / `sd_tensor_free` (LoRA binding and `ref_images` RGB `[3, W, H]` tensor passing)
  - `sd_generate_image` (image synthesis, including `batch_count` and multi-image `sd_result_get_image_count` extraction)
  - `sd_ctx_set_progress_callback` / `sd_cancel_generation` (step progress and cancellation)

## 4. Native Dependencies
- `artmancer.exe` links `stable-diffusion.dll` (MIT, `stable-diffusion.cpp` + `ggml`).
- `stable-diffusion.dll` depends on:
  - `vulkan-1.dll` (system/driver Vulkan ICD loader)
  - `msvcp140.dll`, `msvcp140_codecvt_ids.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, `libomp140.x86_64.dll` (MSVC C++ / OpenMP runtime, staged app-locally in the portable release)
  - Standard Windows system DLLs (`KERNEL32.dll`, `ADVAPI32.dll`, UCRT).
