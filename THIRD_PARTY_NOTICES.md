# Third-Party Notices (Artmancer Windows-x64 AMD/Vulkan Release)

Artmancer itself is licensed under the **Apache License, Version 2.0** (see `LICENSE`).
This portable Windows-x64 AMD/Vulkan release distributes the following third-party components:

---

## 1. stable-diffusion.cpp
- **Upstream:** https://github.com/leejet/stable-diffusion.cpp
- **Pinned Commit:** `e41fd98b81da4239be21ed95f81e2702bced258c`
- **Local Patches Applied:** `scripts/patches/k06_sd_modes.patch` (SHA-256: `9633CD57BF9938D80AD3A6FFA43F172A8A16F04BEB0612BCB2F3B963D123FD3A`, MIT License; adds `Precise`/`Balanced`/`Fast` attention mode gating, `sd_attn_type_supported`, and DGL/SeedVR2 runtime bindings)
- **Distributed Artifact:** `stable-diffusion.dll`
- **License:** MIT License

```text
MIT License

Copyright (c) 2023 leejet

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## 2. ggml (Submodule of stable-diffusion.cpp)
- **Upstream:** https://github.com/ggml-org/ggml
- **Pinned Commit:** `26f3353cd91d165d3668419079b8e79e33454747`
- **Local Patches Applied:** `scripts/patches/k06_ggml_combined.patch` (SHA-256: `546493B06C476E268CA4866E3E6A162AB729FDD73F2FE2501D4918E1FF4CDF22`, MIT License; K01 fused `SCALE`, K03 FP16 attention scores, K04 Wave32 scalar Flash Attention)
- **Distributed Artifact:** Statically linked into `stable-diffusion.dll`
- **License:** MIT License (Copyright (c) 2023-2024 The ggml authors)

---

## 3. Bundled Third-Party Libraries in stable-diffusion.cpp
`stable-diffusion.dll` statically incorporates helper libraries from `stable-diffusion.cpp/thirdparty`:
- `stb_image.h`, `stb_image_resize.h`, `stb_image_write.h` (MIT / Public Domain)
- `json.hpp` (nlohmann/json, MIT License)
- `miniz.h`, `zip.c`, `zip.h` (MIT / Unlicense)
- `darts.h` (BSD-3-Clause, see `LICENSE.darts_clone.txt` in `stable-diffusion.cpp`)

---

## 4. Microsoft Visual C++ Redistributable Runtime DLLs
- **Distributed Artifacts:** `msvcp140.dll`, `msvcp140_codecvt_ids.dll`, `vcruntime140.dll`, `vcruntime140_1.dll`
- **Origin:** Microsoft Visual Studio Build Tools (`VC\Redist\MSVC\...\x64\`)
- **License:** Microsoft Software License Terms (Visual Studio Redistributable Files, app-local deployment permitted)

---

## 5. System / Driver Dependencies (Not Bundled)
- `vulkan-1.dll`: Provided by the system's Vulkan ICD Loader / AMD GPU Driver.
## 6. Bundled Tokenizer Assets
- `crates/krea2/assets/qwen-tokenizer.json`, `crates/krea2/assets/qwen35-tokenizer.json`: Apache License, Version 2.0 (see `crates/krea2/assets/diffusers-LICENSE.txt`).
- `crates/minimax_h3/assets/h3-tokenizer.json`: `FL2VA/tokenizer/tokenizer.json` from `MiniMaxAI/MiniMax-H3`, under the MiniMax H3 Community License Agreement (https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).

## 7. MiniMax H3 Code Port
- `crates/minimax_h3/src/dit.rs`, `sampling.rs` and `vae_video.rs` follow the MiniMax H3 models in Hugging Face Diffusers (`transformer_minimax_h3.py`, `autoencoder_kl_minimax_h3.py`), Copyright 2025-2026 The MiniMax Team and The HuggingFace Team, Apache License, Version 2.0 (see `crates/minimax_h3/assets/diffusers-LICENSE.txt` and `crates/minimax_h3/NOTICE.md`).
- The MiniMax H3 weights themselves are downloaded by the user from `Comfy-Org/MiniMax-H3` and are not distributed with the app; they are under the MiniMax H3 Community License Agreement.
- The audio VAE decoder in `crates/minimax_h3/src/audio_vae.rs` follows diffusers' `AutoencoderKLMiniMaxH3Audio`, Copyright 2025 The MiniMax authors and The HuggingFace Team, Apache License, Version 2.0 (see `crates/minimax_h3/assets/diffusers-LICENSE.txt`).

## 8. AAC Encoder (fdk-aac)
- **Rust bindings:** `fdk-aac` 0.8.0, Copyright Hailey Somerville, MIT License (see `crates/minimax_h3/assets/fdk-aac-rs-LICENSE.txt`); compiled into `Artmancer.exe`.
- **Library:** Fraunhofer FDK AAC Codec Library for Android (`fdk-aac-sys` 0.5.0, bundled sources), Copyright 1995-2018 Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V., Fraunhofer FDK AAC Codec Library for Android License (see `crates/minimax_h3/assets/fdk-aac-NOTICE.txt`); compiled into `Artmancer.exe` to write the AAC sound track of MiniMax H3 videos.
- **Video pictures:** OpenH264 (`openh264` 0.9 and `openh264-sys2` 0.9.10), Copyright 2013 Cisco Systems, BSD 2-Clause License (see `crates/minimax_h3/assets/openh264-LICENSE.txt`); compiled into `Artmancer.exe` to write and read the H.264 pictures of MiniMax H3 videos.
