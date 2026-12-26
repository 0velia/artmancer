# Artmancer AMD/Vulkan Test & Benchmark Report

## 1. Test Environment
- **Validated GPU:** Exclusively **AMD Radeon RX 6800** (16 GB VRAM, `gfx1030`, Device ID `0x73bf`, `Vulkan0`)
- **System:** Windows x64, `31.92 GiB` RAM, AMD Adrenalin `26.8.1` (`32.0.21045.5002`), Vulkan `1.4.315`
- **Pinned Revisions:**
  - `artmancer`: `583a38999e17a5e32e450203884f0e1a2c3fd7f0` (plus `vulkan_c06_benchmark` and C07 release scripts/docs)
  - `stable-diffusion.cpp`: `43c763e8e1ea88b6fa50a0fa32d420c58ae027ff` (`ggml` @ `26f3353cd91d165d3668419079b8e79e33454747`)
- **Model:** Z-Image Turbo (`z_image_turbo_int8_convrot.safetensors` + `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` + `ae.safetensors`), 8 steps, `euler`, `cfg=1.0`, seed `42`
- **NVIDIA / Other GPUs:** `NOT_RUN` (no NVIDIA or 8–12 GB AMD GPUs were tested in this cycle; RX 6700 / RX 6700 XT are listed as community-test candidates only).

---

## 2. Verified Benchmark Results (V06 / C06, RX 6800 `Vulkan0`)

### Rust FFI Benchmark (`512×512`, 8 steps, V06 independent verification)
| Scenario | Runs | `load_s` Median | `gen_s` Median (Range) | Peak VRAM | Peak RAM |
|---|---:|---:|---:|---:|---:|
| Cold start | 3 | `0.44 s` | `24.70 s` (`24.52–24.86 s`) | `10477.8 MiB` | `761.2–998.0 MiB` |
| Warm (after 1 warm-up) | 3 | — | `21.70 s` (`21.68–22.16 s`) | `10477.8 MiB` | `761.7 MiB` |
| Warm soak | 10 | — | `21.86 s` (`21.69–22.46 s`) | `10477.8 MiB` (no drift) | `761.8 MiB` |

### Resolution Scaling (`sd-cli`, C06 baseline)
| Resolution | `dgl` Total | `encode` | `sample` | `vae` | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| `512×512` | `25.52 s` | `1.03 s` | `20.99 s` | `2.88 s` | `6310.3 MiB` |
| `768×768` | `81.32 s` | `1.02 s` | `73.23 s` | `6.49 s` | `6960.4 MiB` |
| `1024×1024` | `181.72 s` | `1.04 s` | `171.51 s` | `8.51 s` | `10408.6 MiB` |

---

## 3. Functional & Stability Checks (V04–V06)
- **Unit & Integration Tests:** `cargo test -p app --features vulkan` → `38 passed, 0 failed, 3 ignored`.
- **1024×1024 & Unload/Reload Cycles (V06):** `1024×1024` cold `180.44 s` (`9261.4 MiB` VRAM); `Unload` freed VRAM to `798.8 MiB` across two cycles; reload matched seed output (`seed_match_gen2=true`); cancellation (`STOP`) verified (`cancelled=true` in `5.01 s`).
- **GUI Acceptance (V05/V06):** Live progress and UI responsiveness verified (`SMTO_ABORTIFHUNG`), `2× 512×512` PNGs generated, `STOP` and `Unload` (`8886.6 → 523.8 MiB`) verified.
- **Live OOM Test (`>=8192×8192`):** `NOT_RUN` (guarded by `sizes::MAX_PIXELS = 2368 * 1776`).

---

## 4. C06b Bottleneck Summary (No Experimental Kernels Shipped)
- `SOFT_MAX` scales `95.58×` (`91.21 ms → 8,717.87 ms` for 2 steps) at `1024×1024` due to `DATA_CACHE_SIZE=16` register-cache overflow in `soft_max.comp`.
- Separate `SCALE` pass (`28.8%` GPU time) and `FP32` attention GEMMs (`35.5%`) dominate `1024×1024` sampling.
- Scalar Flash Attention (`FA_SCALAR`) on RDNA2 (`matrix cores: none`) causes VGPR spilling (`236 VGPRs`, `736 B` scratch, `12.5%` occupancy) and `2×–4×` slowdown, so default normal attention is retained.
