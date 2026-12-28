//! MiniMax-H3's text conditioning: Qwen3-VL-32B, truncated to its first 50 layers,
//! with the raw H3 token layout (`<Picture 1>: <|vision_start|>...<|vision_end|>prompt`)
//! and modality tags for the DiT's AdaLN.

use std::path::{Path, PathBuf};

use candle_core::{DType, Device, Result, Tensor};
use krea2::text::{Config, Prompts, TextEncoder};
use krea2::vision::{self, Eyes};
use krea2::weights::Weights;

/// One picture the text encoder looks at (first or last frame for I2V), already resized
/// to the canvas the video is made at. Both sides must be multiples of 32.
pub struct H3Picture<'a> {
    pub width: usize,
    pub height: usize,
    /// RGB bytes, 3 * width * height.
    pub rgb: &'a [u8],
}

pub struct Text {
    encoder: TextEncoder,
    prompts: Prompts,
    file: PathBuf,
    device: Device,
}

pub struct Condition {
    /// [1, L, 5120] BF16, the unnormalised hidden state after layer 50.
    pub states: Tensor,
    /// Per token: 1 for words, 0 for a picture block (including its vision start/end).
    pub tags: Vec<u8>,
}

impl Text {
    pub fn load(file: &Path, tokenizer_json: &[u8], device: &Device) -> Result<Self> {
        let prompts = Prompts::from_bytes(tokenizer_json)?;
        let mut w = Weights::open(&[file])?;
        let encoder = TextEncoder::load(Config::qwen3_vl_32b(), &mut w, DType::BF16, device)?;
        Ok(Self { encoder, prompts, file: file.to_path_buf(), device: device.clone() })
    }

    /// Encodes a prompt, with the given pictures in order as `<Picture 1>`, `<Picture 2>`.
    /// T2V has none; I2V has the first frame, then the last frame when there is one.
    pub fn encode(&self, prompt: &str, pictures: &[H3Picture]) -> Result<Condition> {
        let mut ids: Vec<u32> = Vec::new();
        let mut tags: Vec<u8> = Vec::new();
        let vision_start = self.prompts.ids("<|vision_start|>")?;
        let vision_end = self.prompts.ids("<|vision_end|>")?;
        let pad_id = self.prompts.ids("<|image_pad|>")?;
        let pad = *pad_id.first().ok_or_else(|| candle_core::Error::msg("the word list has no <|image_pad|>"))?;
        let mut starts = Vec::with_capacity(pictures.len());
        for (i, pic) in pictures.iter().enumerate() {
            if pic.width % 32 != 0 || pic.height % 32 != 0 {
                candle_core::bail!("a picture for the text encoder must have both sides a multiple of 32, not {} x {}", pic.width, pic.height)
            }
            let label = self.prompts.ids(&format!("<Picture {}>: ", i + 1))?;
            ids.extend(&label);
            tags.extend(std::iter::repeat_n(1u8, label.len()));
            ids.extend(&vision_start);
            tags.extend(std::iter::repeat_n(0u8, vision_start.len()));
            let n = pic.width * pic.height / 1024;
            starts.push(ids.len());
            ids.extend(std::iter::repeat_n(pad, n));
            tags.extend(std::iter::repeat_n(0u8, n));
            ids.extend(&vision_end);
            tags.extend(std::iter::repeat_n(0u8, vision_end.len()));
        }
        let words = self.prompts.ids(prompt)?;
        ids.extend(&words);
        tags.extend(std::iter::repeat_n(1u8, words.len()));
        if ids.is_empty() {
            ids.push(151643);
            tags.push(1);
        }
        // The vision blocks replace the <|image_pad|> tokens; collect what the eyes saw.
        let states = if starts.is_empty() {
            self.encoder.encode_seeing(&ids, &[])?
        } else {
            let mut w = Weights::open(&[self.file.clone()])?;
            let eyes = Eyes::load(vision::Config::qwen3_vl_8b(), &mut w, &self.device)?;
            let mut photos = Vec::with_capacity(pictures.len());
            for (pic, &at) in pictures.iter().zip(&starts) {
                let tensor = rgb_tensor(pic)?;
                photos.push((eyes.look(&tensor)?, at));
            }
            drop(eyes);
            self.device.synchronize()?;
            self.encoder.encode_seeing(&ids, &photos)?
        };
        Ok(Condition { states: states.squeeze(2)?, tags })
    }
}

/// (3, height, width) f32 in [-1, 1], as Qwen3-VL sees a picture.
fn rgb_tensor(pic: &H3Picture) -> Result<Tensor> {
    let (w, h) = (pic.width, pic.height);
    if pic.rgb.len() != w * h * 3 {
        candle_core::bail!("picture has {} bytes, expected {}", pic.rgb.len(), w * h * 3)
    }
    let mut out = vec![0f32; 3 * w * h];
    for i in 0..w * h {
        for c in 0..3 {
            out[c * w * h + i] = pic.rgb[i * 3 + c] as f32 / 127.5 - 1.0;
        }
    }
    Tensor::from_vec(out, (3, h, w), &Device::Cpu)
}

/// The text token ids for a prompt with optional pictures, without encoding.
pub fn tokenize(prompts: &Prompts, prompt: &str, sizes: &[(usize, usize)]) -> Result<(Vec<u32>, Vec<u8>)> {
    let mut ids = Vec::new();
    let mut tags = Vec::new();
    let start = prompts.ids("<|vision_start|>")?;
    let end = prompts.ids("<|vision_end|>")?;
    let pad = *prompts.ids("<|image_pad|>")?.first().ok_or_else(|| candle_core::Error::msg("no image pad"))?;
    for (i, &(w, h)) in sizes.iter().enumerate() {
        let label = prompts.ids(&format!("<Picture {}>: ", i + 1))?;
        ids.extend(&label);
        tags.extend(std::iter::repeat_n(1u8, label.len()));
        ids.extend(&start);
        tags.extend(std::iter::repeat_n(0u8, start.len()));
        let n = w * h / 1024;
        ids.extend(std::iter::repeat_n(pad, n));
        tags.extend(std::iter::repeat_n(0u8, n));
        ids.extend(&end);
        tags.extend(std::iter::repeat_n(0u8, end.len()));
    }
    let words = prompts.ids(prompt)?;
    ids.extend(&words);
    tags.extend(std::iter::repeat_n(1u8, words.len()));
    Ok((ids, tags))
}
