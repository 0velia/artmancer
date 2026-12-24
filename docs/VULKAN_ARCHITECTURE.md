# Vulkan Backend Architecture (Developer Notes)

## 1. Overview
Artmancer's AMD/Vulkan support compiles `crates/app` with `--features vulkan` (and without `cuda`), routing image generation through `stable-diffusion.cpp` (`43c763e8e1ea88b6fa50a0fa32d420c58ae027ff`) via a minimal C-ABI FFI layer. No CUDA, Python, or ComfyUI runtime is required.

## 2. Backend Abstraction (`crates/app/src/worker.rs`)
- `BackendKind` (`Cuda`, `Vulkan`), `BackendChoice` (`Auto`, `Cuda`, `Vulkan`), `BackendCapabilities`, and `BackendDevice` isolate GPU-specific logic from the UI and job queue.
- `resolve_backend_with()` probes available backends (`probe_cuda()`, `probe_vulkan()`). In `vulkan`-only builds, `Auto` resolves to `Vulkan` (`Vulkan0`), while `Cuda` reports unavailable.
- `BackendDevice::memory_note()` queries `sd_ffi::device_memory(device_name)` dynamically via Vulkan device memory properties without hardcoded GPU or VRAM assumptions.
- `Job::Unload` drops the active `Model::SdVulkan` instance, freeing `sd_ctx_t` via `Drop`.

## 3. C-API & Rust FFI (`crates/app/src/sd_ffi.rs`)
- Links dynamically against `stable-diffusion.lib` / `stable-diffusion.dll` (configured in `crates/app/build.rs`, overridable via `SD_CPP_BUILD_DIR`).
- Key C-API entry points used from `include/stable-diffusion.h`:
  - `sd_list_devices` / `sd_device_memory` (device enumeration and VRAM reporting)
  - `sd_ctx_create` / `sd_ctx_free` (model context lifecycle for `ZImage` + GGUF text encoder + VAE)
  - `sd_generate_image` (image synthesis)
  - `sd_ctx_set_progress_callback` / `sd_cancel_generation` (step progress and cancellation)

## 4. Native Dependencies
- `artmancer.exe` links `stable-diffusion.dll` (MIT, `stable-diffusion.cpp` + `ggml`).
- `stable-diffusion.dll` depends on:
  - `vulkan-1.dll` (system/driver Vulkan ICD loader)
  - `msvcp140.dll`, `msvcp140_codecvt_ids.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`, `libomp140.x86_64.dll` (MSVC C++ / OpenMP runtime, staged app-locally in the portable release)
  - Standard Windows system DLLs (`KERNEL32.dll`, `ADVAPI32.dll`, UCRT).
