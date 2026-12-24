# Artmancer – Portable Windows-x64 AMD (Vulkan) Release

This is a portable **Windows-x64** build of Artmancer using the **Vulkan backend** (`stable-diffusion.cpp` @ `43c763e8e1ea88b6fa50a0fa32d420c58ae027ff`), with **no CUDA, Python, or ComfyUI dependencies**.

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

No model weights are bundled in this release.

Create a model directory (for example `models\z_image_turbo\`), select it in Artmancer's Settings (**Folders**), and place the following three components (**Z-Image Turbo**, `Apache-2.0`):

1. **Diffusion Model (`z_image_turbo_int8_convrot.safetensors`)**
   - Source: `Comfy-Org/z_image_turbo` (commit `6fc90a3b1b653e935a0d175e260736de25b84df5`, `split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors`)
   - Size: `6,201,001,296 B`
   - SHA-256: `be517ebd47c912a5626a588e1aeea43e6be4a43c0cdcd2b48a2a780d9f358635`
2. **Text Encoder / LLM (`Qwen3-4B-Instruct-2507-Q4_K_M.gguf`)**
   - Source: `unsloth/Qwen3-4B-Instruct-2507-GGUF`
   - Size: `2,497,281,120 B`
   - SHA-256: `3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597`
   - **Important:** `qwen_3_4b_fp8_mixed.safetensors` is **not** supported by `stable-diffusion.cpp` (`43c763e`) due to `[160, 4096, 1, 1]` `weight_scale` tensors.
3. **VAE (`ae.safetensors`)**
   - Source: `Comfy-Org/z_image_turbo`
   - Size: `335,304,388 B`
   - SHA-256: `afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38`

---

## 4. Supported Features & Backend Options

- **Backend Selector (UI):** `Auto` (selects `Vulkan` since CUDA is not compiled in), `Vulkan` (active), and `CUDA` (disabled / unavailable in this build).
- **Supported Features:**
  - Text-to-image generation with Z-Image Turbo (`GGUF` text encoder + `safetensors` DiT & VAE)
  - Live step progress and responsive UI during generation
  - In-flight cancellation (`STOP` / `sd_cancel_generation`)
  - Explicit VRAM model unloading (`Unload`)
  - Resolution guard via `sizes::MAX_PIXELS` (`2368 × 1776`)

---

## 5. Known Limitations & Release Notes (C06/C06b Findings)

This release ships the V06-validated `stable-diffusion.cpp` (`43c763e`) baseline **without experimental kernel or shader modifications**:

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
