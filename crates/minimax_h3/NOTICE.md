# MiniMax H3 crate: attribution

- `src/dit.rs`, `src/sampling.rs` and the decoder in `src/vae_video.rs` follow the MiniMax H3
  parts of Hugging Face Diffusers (`src/diffusers/models/transformers/transformer_minimax_h3.py`,
  `src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py`), Apache License 2.0,
  Copyright 2025–2026 The MiniMax Team / The MiniMax and HuggingFace Teams. See
  `assets/diffusers-LICENSE.txt`. The Rust code is a port for Candle and keeps the checkpoint's
  tensor names; it is not a copy of the original files.
- `assets/h3-tokenizer.json` is `FL2VA/tokenizer/tokenizer.json` from `MiniMaxAI/MiniMax-H3`
  (Qwen3-VL). The MiniMax H3 model and its files are under the MiniMax H3 Community License
  Agreement: https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE
- The weights the crate loads are not part of this repository.
