pub mod audio_vae;
pub mod dit;
pub mod mp4;
pub mod pipeline;
pub mod sampling;
pub mod text;
pub mod vae_video;

/// The Qwen3-VL tokenizer that MiniMax-H3 reads prompts with, from
/// `MiniMaxAI/MiniMax-H3` `FL2VA/tokenizer/tokenizer.json`.
pub const TOKENIZER_JSON: &[u8] = include_bytes!("../assets/h3-tokenizer.json");
