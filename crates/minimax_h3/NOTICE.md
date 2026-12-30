# MiniMax H3 crate: attribution

- `src/dit.rs`, `src/sampling.rs` and the decoder in `src/vae_video.rs` follow the MiniMax H3
  parts of Hugging Face Diffusers (`src/diffusers/models/transformers/transformer_minimax_h3.py`,
  `src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py`), Apache License 2.0,
  Copyright 2025–2026 The MiniMax Team / The MiniMax and HuggingFace Teams. See
  `assets/diffusers-LICENSE.txt`. The Rust code is a port for Candle and keeps the checkpoint's
  tensor names; it is not a copy of the original files.
- `src/audio_vae.rs` follows diffusers' `AutoencoderKLMiniMaxH3Audio` (BigVGAN audio decoder),
  Apache License 2.0, Copyright 2025 The MiniMax authors and The HuggingFace Team.
- `src/dit.rs` and `crates/krea2/src/lora.rs` read MiniMax H3 LoRA files named after the
  checkpoint's own layers or after diffusers' `MiniMaxH3Transformer3DModel` (Apache-2.0, see
  above). The Rust mapping is our own.
- `src/mp4.rs` writes AAC sound with `fdk-aac` (MIT bindings by Hailey Somerville) around the
  bundled Fraunhofer FDK AAC Codec Library (Fraunhofer FDK AAC license), and reads it back the
  same way. Texts are in `assets/fdk-aac-rs-LICENSE.txt` and `assets/fdk-aac-NOTICE.txt`.
- `src/mp4.rs` writes and reads the H.264 pictures with OpenH264 (Cisco, BSD 2-Clause). See
  `assets/openh264-LICENSE.txt`.
- `assets/h3-tokenizer.json` is `FL2VA/tokenizer/tokenizer.json` from `MiniMaxAI/MiniMax-H3`
  (Qwen3-VL). The MiniMax H3 model and its files are under the MiniMax H3 Community License
  Agreement: https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE
- The weights the crate loads are not part of this repository.
