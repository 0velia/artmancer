//! Tells what a model file is from the names inside it, without reading the
//! weights. Folders do not matter, and file names only in one case.

use std::path::Path;

use candle_core::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::lora;
use crate::weights::header;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Part {
    /// Krea 2 itself, or a model made from it.
    ImageModel,
    /// Qwen3-VL-4B.
    TextEncoder,
    /// A Qwen3.5 of another size, which can write prompts but not read them for an image
    /// model.
    Writer,
    /// The Qwen Image VAE. The one of Wan 2.1 has the same shape.
    Decoder,
    /// A LoRA for Krea 2.
    Lora,
    /// SeedVR2 7B, which makes pictures larger.
    Upscaler,
    /// The autoencoder that belongs to it.
    UpscalerVae,
    /// Kandinsky ImageSR 2.0, which does the same. Its VAE is that of Z-Image.
    Kandinsky,
    /// MOSS-Image, or a model made from it.
    Moss,
    /// Qwen3.5 9B, which reads prompts for MOSS-Image, and can write them too.
    MossText,
    /// The FLUX.2 VAE, or its smaller version.
    MossDecoder,
    MossLora,
    /// Qwen Image 2.1, or a model made from it.
    Qwen21,
    /// Qwen3-VL 8B, which reads prompts for it.
    Qwen21Text,
    Qwen21Decoder,
    Qwen21Lora,
    /// Z-Image, or a model made from it.
    ZImage,
    /// Plain Qwen3 4B, which reads prompts for it.
    ZImageText,
    /// The FLUX.1 VAE.
    ZImageDecoder,
    ZImageLora,
    /// FLUX.2 Klein 4B, or a model made from it. Its text encoder is ZImageText, and its
    /// VAE MossDecoder.
    Klein4,
    Klein4Lora,
    /// FLUX.2 Klein 9B, or a model made from it.
    Klein9,
    /// Plain Qwen3 8B, which reads prompts for it.
    Klein9Text,
    Klein9Lora,
    /// Qwen Image Edit 2511 (1.0), or a model made from it.
    QwenEdit2511,
    /// Qwen2.5-VL 7B, which reads prompts for Qwen Image Edit 2511.
    QwenEdit2511Text,
    QwenEdit2511Lora,
    /// MiniMax-H3, which makes videos from words.
    H3,
    /// Qwen3-VL 32B, which reads prompts for MiniMax-H3.
    H3Text,
    /// The MiniMax-H3 video VAE.
    H3Vae,
    /// The MiniMax-H3 audio VAE.
    H3AudioVae,
    /// A LoRA for MiniMax-H3.
    H3Lora,
}

/// `None` for a file this app has no use for.
pub fn recognise(path: &Path) -> Result<Option<Part>> {
    let header = header(path)?;
    let Value::Object(names) = &header else { return Ok(None) };
    let shape = |name: &str| -> Option<Vec<u64>> { names.get(name)?["shape"].as_array()?.iter().map(Value::as_u64).collect() };
    let after = |prefixes: &[&str], name: &str| prefixes.iter().find_map(|p| shape(&format!("{p}{name}")));

    let model = ["", "model.diffusion_model.", "diffusion_model."];
    if after(&model, "txtfusion.projector.weight").is_some() {
        return Ok((after(&model, "first.weight") == Some(vec![6144, 64])).then_some(Part::ImageModel));
    }
    if after(&model, "video_patch_proj.weight") == Some(vec![5376, 96]) && after(&model, "audio_patch_proj.weight") == Some(vec![5376, 32]) {
        return Ok(Some(Part::H3));
    }
    if shape("decoder.x_embedder.weight") == Some(vec![2048, 24]) && shape("post_quant_conv.weight") == Some(vec![24, 24, 1, 1, 1]) {
        return Ok(Some(Part::H3Vae));
    }
    if shape("dec_in_proj.weight") == Some(vec![2048, 32, 1]) && shape("decoder.conv_pre.weight") == Some(vec![1024, 2048, 7]) {
        return Ok(Some(Part::H3AudioVae));
    }
    let text = ["model.language_model.", "language_model.model.", "model."];
    if after(&text, "layers.0.self_attn.q_proj.weight_scale") == Some(vec![8192, 1])
        && after(&text, "layers.0.mlp.gate_proj.weight_scale") == Some(vec![25600, 1])
        && after(&text, "embed_tokens.weight") == Some(vec![151936, 5120])
    {
        return Ok(Some(Part::H3Text));
    }
    if after(&text, "layers.0.linear_attn.A_log").is_some() {
        // Not the ones with many experts.
        return Ok(after(&text, "layers.0.mlp.gate_proj.weight").map(|s| if s == [12288, 4096] { Part::MossText } else { Part::Writer }));
    }
    if after(&model, "shared_block_modulation.weight").is_some() {
        return Ok((after(&model, "video_embedder.weight") == Some(vec![3072, 128])).then_some(Part::Moss));
    }
    if shape("bn.running_mean") == Some(vec![128]) && (shape("decoder.conv_in.weight").is_some()) {
        return Ok(Some(Part::MossDecoder));
    }
    if after(&model, "double_stream_modulation_img.lin.weight").is_some() {
        // FLUX.2 dev is wider, and takes its guidance as a number.
        if after(&model, "guidance_in.in_layer.weight").is_some() {
            return Ok(None);
        }
        let [first, text] = ["img_in.weight", "txt_in.weight"].map(|n| after(&model, n).unwrap_or_default());
        return Ok(match (&first[..], &text[..]) {
            ([3072, 128], [3072, 7680]) => Some(Part::Klein4),
            ([4096, 128], [4096, 12288]) => Some(Part::Klein9),
            _ => None,
        });
    }
    if after(&model, "cap_pad_token").is_some() {
        // Lumina 2, which it comes from, has none, and the one for editing has eyes.
        let known = after(&model, "cap_embedder.1.weight") == Some(vec![3840, 2560]) && after(&model, "siglip_embedder.1.weight").is_none();
        return Ok(known.then_some(Part::ZImage));
    }
    if shape("decoder.conv_in.weight") == Some(vec![512, 16, 3, 3]) {
        // The one of Stable Diffusion 3 has the same shape: only the name can tell.
        let other = path.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().contains("sd3"));
        return Ok((!other).then_some(Part::ZImageDecoder));
    }
    if after(&model, "txt_in.text_norm.weight").is_some() {
        return Ok((after(&model, "img_in.weight") == Some(vec![4096, 64])).then_some(Part::Qwen21));
    }
    if after(&model, "img_in.weight") == Some(vec![3072, 64]) && after(&model, "txt_in.weight") == Some(vec![3072, 3584]) {
        return Ok(Some(Part::QwenEdit2511));
    }
    let qwen25_width = after(&text, "embed_tokens.weight")
        .and_then(|s| s.get(1).copied())
        .or_else(|| after(&text, "layers.1.mlp.down_proj.weight_scale").and_then(|s| s.first().copied()))
        .or_else(|| after(&text, "layers.1.mlp.down_proj.weight").and_then(|s| s.first().copied()));
    if qwen25_width == Some(3584)
        && after(&text, "layers.0.self_attn.q_norm.weight").is_none()
        && (names.keys().any(|n| n.starts_with("model.visual.") || n.starts_with("visual."))
            || path.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().contains("vl")))
    {
        return Ok(Some(Part::QwenEdit2511Text));
    }
    let width = after(&text, "embed_tokens.weight").and_then(|s| s.get(1).copied());
    if let Some(part) = width.and_then(|w| [(2560, Part::TextEncoder), (4096, Part::Qwen21Text)].into_iter().find(|(n, _)| *n == w)) {
        // Plain Qwen3 has the same shapes. The VL one also has eyes, unless
        // someone cut them off; then only the file's name can tell.
        let named = path.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().contains("vl"));
        let sees = named || names.keys().any(|n| n.starts_with("model.visual.") || n.starts_with("visual."));
        let part = match (sees, part.1) {
            (true, part) => Some(part),
            (false, Part::TextEncoder) => Some(Part::ZImageText),
            (false, _) => Some(Part::Klein9Text),
        };
        return Ok(part.filter(|_| after(&text, "layers.0.self_attn.q_norm.weight").is_some()));
    }
    // Its kernels are flat, or one deep in ComfyUI's file.
    if let Some([1152, 64, .., 3, 3]) = shape("decoder.conv1.weight").or_else(|| shape("decoder.conv_in.weight")).as_deref() {
        return Ok(Some(Part::Qwen21Decoder));
    }
    let decoder = shape("decoder.conv1.weight").or_else(|| shape("decoder.conv_in.weight"));
    if decoder == Some(vec![384, 16, 3, 3, 3]) && (shape("conv2.weight").is_some() || shape("post_quant_conv.weight").is_some()) {
        return Ok(Some(Part::Decoder));
    }
    if after(&model, "blocks.0.attn.proj_qkv.vid.weight") == Some(vec![9216, 3072]) && after(&model, "vid_in.proj.weight") == Some(vec![3072, 132]) {
        return Ok(Some(Part::Upscaler));
    }
    if shape("visual_transformer_blocks.0.xattn_bias_table").is_some() {
        // There are smaller ones too, which need other code.
        let known = shape("visual_transformer_blocks.49.feed_forward.in_layer.weight") == Some(vec![10240, 2560]);
        return Ok(known.then_some(Part::Kandinsky));
    }
    if shape("decoder.up_blocks.0.upsamplers.0.upscale_conv.weight") == Some(vec![4096, 512, 1, 1, 1]) {
        return Ok(Some(Part::UpscalerVae));
    }
    let all = names.keys().filter_map(|n| Some((n.clone(), shape(n)?.into_iter().map(|d| d as usize).collect())));
    Ok(lora::family_of(all).map(|f| match f {
        lora::Family::Krea2 => Part::Lora,
        lora::Family::Moss => Part::MossLora,
        lora::Family::Qwen21 => Part::Qwen21Lora,
        lora::Family::ZImage => Part::ZImageLora,
        lora::Family::Klein4 => Part::Klein4Lora,
        lora::Family::Klein9 => Part::Klein9Lora,
        lora::Family::MiniMaxH3 => Part::H3Lora,
    }))
}
