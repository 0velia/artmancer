//! LoRA files: small additions to a model that teach it a style or a subject.
//! Trainers name the layers in different ways; this finds the official name.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::OnceLock;

use candle_core::{DType, Result, Tensor};

use crate::linear::Change;
use crate::weights::Weights;

/// Official and diffusers names of the parts of a block.
const PARTS: [(&str, &str); 8] = [
    ("attn.wq", "attn.to_q"),
    ("attn.wk", "attn.to_k"),
    ("attn.wv", "attn.to_v"),
    ("attn.gate", "attn.to_gate"),
    ("attn.wo", "attn.to_out.0"),
    ("mlp.gate", "ff.gate"),
    ("mlp.up", "ff.up"),
    ("mlp.down", "ff.down"),
];
const OTHERS: [(&str, &str); 8] = [
    ("first", "img_in"),
    ("tmlp.0", "time_embed.linear_1"),
    ("tmlp.2", "time_embed.linear_2"),
    ("tproj.1", "time_mod_proj"),
    ("txtmlp.1", "txt_in.linear_1"),
    ("txtmlp.3", "txt_in.linear_2"),
    ("txtfusion.projector", "text_fusion.projector"),
    ("last.linear", "final_layer.linear"),
];
const PREFIXES: [&str; 6] = ["base_model.model.", "model.diffusion_model.", "diffusion_model.", "transformer.", "lora_unet_", "lycoris_"];

/// Which image model a LoRA changes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Krea2,
    Moss,
    Qwen21,
    ZImage,
    Klein4,
    Klein9,
}

type Names = HashMap<String, String>;

fn flat(name: &str) -> String {
    name.replace('.', "_")
}

/// The same for MOSS-Image, where all trainers keep the official names.
fn moss_names() -> &'static Names {
    static NAMES: OnceLock<Names> = OnceLock::new();
    NAMES.get_or_init(|| {
        let ends = ["video_embedder", "text_embedder.proj", "time_embedding.0", "time_embedding.2", "shared_block_modulation", "video_head_modulation", "final_linear_video"];
        let mut all: Vec<String> = ends.map(String::from).to_vec();
        for i in 0..42 {
            all.extend(["q", "k", "v", "qkv", "o", "ffn_up_gate", "ffn_down"].map(|p| format!("layers.{i}.proj.{p}")));
        }
        for i in 0..2 {
            all.extend(["qkv", "proj", "ffn_up", "ffn_gate", "ffn_down"].map(|p| format!("text_embedder.blocks.{i}.{p}")));
        }
        all.into_iter().map(|n| (flat(&n), n)).collect()
    })
}

/// Every known name for Krea 2, with `_` for `.`, and the official one.
fn krea_names() -> &'static Names {
    static NAMES: OnceLock<Names> = OnceLock::new();
    NAMES.get_or_init(|| {
        let mut pairs: Vec<(String, String)> = OTHERS.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
        let groups = [("blocks", "transformer_blocks", 28), ("txtfusion.layerwise_blocks", "text_fusion.layerwise_blocks", 2), ("txtfusion.refiner_blocks", "text_fusion.refiner_blocks", 2)];
        for (official, diffusers, count) in groups {
            for i in 0..count {
                pairs.extend(PARTS.iter().map(|(a, b)| (format!("{official}.{i}.{a}"), format!("{diffusers}.{i}.{b}"))));
                pairs.push((format!("{official}.{i}.attn.wo"), format!("{diffusers}.{i}.attn.to_out")));
            }
        }
        pairs.iter().flat_map(|(a, b)| [(flat(a), a.clone()), (flat(b), a.clone())]).collect()
    })
}

/// The same for Qwen Image 2.1.
fn qwen_names() -> &'static Names {
    static NAMES: OnceLock<Names> = OnceLock::new();
    NAMES.get_or_init(|| {
        let time = "time_text_embed.timestep_embedder.linear";
        let mut all: Vec<String> = ["img_in", "txt_in.in_layer", "txt_in.out_layer", "modulation.1", "norm_out.linear", "proj_out"].map(String::from).to_vec();
        all.extend([format!("{time}_1"), format!("{time}_2")]);
        for i in 0..32 {
            let parts = ["attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "img_mlp.gate_layer", "img_mlp.proj", "img_mlp.gate_up", "img_mlp.out"];
            all.extend(parts.map(|p| format!("transformer_blocks.{i}.{p}")));
        }
        let short = all.iter().filter_map(|n| Some((flat(n.strip_suffix(".0")?), n.clone()))).collect::<Vec<_>>();
        all.into_iter().map(|n| (flat(&n), n)).chain(short).collect()
    })
}

/// The same for Z-Image: ComfyUI's names, and those of its official file. The parts of a
/// block have short names here.
fn zimage_names() -> &'static Names {
    static NAMES: OnceLock<Names> = OnceLock::new();
    NAMES.get_or_init(|| {
        let mut pairs: Vec<(String, String)> = ["cap_embedder.1", "t_embedder.mlp.0", "t_embedder.mlp.2"].map(|n| (n.into(), n.into())).to_vec();
        for (first, last) in [("x_embedder", "final_layer"), ("all_x_embedder.2-1", "all_final_layer.2-1")] {
            pairs.push((first.into(), "x_embedder".into()));
            pairs.extend(["adaLN_modulation.1", "linear"].map(|p| (format!("{last}.{p}"), format!("final_layer.{p}"))));
        }
        let attention = [("q", "to_q"), ("k", "to_k"), ("v", "to_v"), ("qkv", "qkv"), ("out", "out"), ("out", "to_out.0"), ("out", "to_out")];
        let parts: Vec<(&str, String)> = attention.into_iter().map(|(a, b)| (a, format!("attention.{b}"))).collect();
        let others = [("w1", "feed_forward.w1"), ("w2", "feed_forward.w2"), ("w3", "feed_forward.w3"), ("adjust", "adaLN_modulation.0")];
        let parts: Vec<(&str, String)> = parts.into_iter().chain(others.map(|(a, b)| (a, b.to_string()))).collect();
        for (group, count) in [("layers", 30), ("noise_refiner", 2), ("context_refiner", 2)] {
            for i in 0..count {
                pairs.extend(parts.iter().map(|(a, b)| (format!("{group}.{i}.{b}"), format!("{group}.{i}.{a}"))));
            }
        }
        pairs.into_iter().map(|(a, b)| (flat(&a), b)).collect()
    })
}

/// The same for FLUX.2 Klein, which has this many blocks of both kinds: the names of the
/// official file, and those of diffusers.
fn klein_names(doubles: usize, singles: usize) -> Names {
    let ends = [
        ("img_in", "x_embedder"),
        ("txt_in", "context_embedder"),
        ("time_in.in_layer", "time_guidance_embed.timestep_embedder.linear_1"),
        ("time_in.out_layer", "time_guidance_embed.timestep_embedder.linear_2"),
        ("double_stream_modulation_img.lin", "double_stream_modulation_img.linear"),
        ("double_stream_modulation_txt.lin", "double_stream_modulation_txt.linear"),
        ("single_stream_modulation.lin", "single_stream_modulation.linear"),
        ("final_layer.linear", "proj_out"),
    ];
    let mut pairs: Vec<(String, String)> = ends.map(|(a, b)| (a.into(), b.into())).to_vec();
    // Diffusers has the two halves of this one the other way around.
    pairs.push(("final_layer.adaLN_modulation.1".into(), "final_layer.adaLN_modulation.1".into()));
    let parts = [
        ("img_attn.q", "attn.to_q"),
        ("img_attn.k", "attn.to_k"),
        ("img_attn.v", "attn.to_v"),
        ("img_attn.qkv", "img_attn.qkv"),
        ("img_attn.proj", "attn.to_out.0"),
        ("img_attn.proj", "attn.to_out"),
        ("img_mlp.0", "ff.linear_in"),
        ("img_mlp.2", "ff.linear_out"),
        ("txt_attn.q", "attn.add_q_proj"),
        ("txt_attn.k", "attn.add_k_proj"),
        ("txt_attn.v", "attn.add_v_proj"),
        ("txt_attn.qkv", "txt_attn.qkv"),
        ("txt_attn.proj", "attn.to_add_out"),
        ("txt_mlp.0", "ff_context.linear_in"),
        ("txt_mlp.2", "ff_context.linear_out"),
    ];
    for i in 0..doubles {
        pairs.extend(parts.iter().map(|(a, b)| (format!("double_blocks.{i}.{a}"), format!("transformer_blocks.{i}.{b}"))));
    }
    for i in 0..singles {
        let parts = [("linear1", "attn.to_qkv_mlp_proj"), ("linear2", "attn.to_out"), ("linear2", "attn.to_out.0")];
        pairs.extend(parts.iter().map(|(a, b)| (format!("single_blocks.{i}.{a}"), format!("single_transformer_blocks.{i}.{b}"))));
    }
    pairs.iter().flat_map(|(a, b)| [(flat(a), a.clone()), (flat(b), a.clone())]).collect()
}

/// Whether only models of the FLUX kind have a layer of this name.
fn like_flux(name: &str) -> bool {
    ["double_blocks_", "single_blocks_", "single_transformer_blocks_"].iter().any(|s| name.starts_with(s))
        || (name.starts_with("transformer_blocks_") && ["add_q_proj", "add_k_proj", "add_v_proj", "to_add_out", "ff_context"].iter().any(|p| name.contains(p)))
}

/// Columns and rows of a layer of FLUX.2 Klein, for the width of the model. Those of the
/// older FLUX.1, which has many of the names, differ.
fn klein_shape(name: &str, width: usize) -> Option<(usize, usize)> {
    let part = name.splitn(3, '.').nth(2)?;
    Some(match part {
        "linear1" => (width, 9 * width),
        "linear2" => (4 * width, width),
        "img_attn.qkv" | "txt_attn.qkv" => (width, 3 * width),
        "img_mlp.0" | "txt_mlp.0" => (width, 6 * width),
        "img_mlp.2" | "txt_mlp.2" => (3 * width, width),
        p if p.contains("_attn.") => (width, width),
        _ => return None,
    })
}

/// Which Klein these tensors are for, if all of them fit one.
fn klein_of(all: &[(String, Vec<usize>)]) -> Option<Family> {
    let mut layers: HashMap<String, HashMap<&str, &[usize]>> = HashMap::new();
    for (tensor, shape) in all {
        let (name, kind) = place(tensor)?;
        layers.entry(name).or_default().insert(kind, shape);
    }
    [(Family::Klein4, 3072), (Family::Klein9, 4096)].into_iter().find_map(|(family, width)| {
        let fits = layers.iter().all(|(name, parts)| {
            let Some(name) = names(family).get(name) else { return false };
            let Some((columns, rows)) = klein_shape(name, width) else { return true };
            let side = |kind: &str, i: usize| parts.get(kind).and_then(|s| s.get(i).copied());
            // Either half of a LoKr may itself be a product.
            let half = |whole: &str, part: &str, i: usize| side(whole, i).or_else(|| side(part, i));
            let ours = side("down", 1).or_else(|| Some(half("small", "small b", 1)? * half("large", "large b", 1)?));
            let theirs = side("up", 0).or_else(|| Some(half("small", "small a", 0)? * half("large", "large a", 0)?));
            ours == Some(columns) && theirs == Some(rows)
        });
        fits.then_some(family)
    })
}

fn names(family: Family) -> &'static Names {
    match family {
        Family::Krea2 => krea_names(),
        Family::Moss => moss_names(),
        Family::Qwen21 => qwen_names(),
        Family::ZImage => zimage_names(),
        Family::Klein4 => {
            static NAMES: OnceLock<Names> = OnceLock::new();
            NAMES.get_or_init(|| klein_names(5, 20))
        }
        Family::Klein9 => {
            static NAMES: OnceLock<Names> = OnceLock::new();
            NAMES.get_or_init(|| klein_names(8, 24))
        }
    }
}

/// The name of the layer a tensor belongs to, with `_` for `.`, and what it is for that
/// layer.
fn place(tensor: &str) -> Option<(String, &'static str)> {
    let endings = [
        (".lora_down.weight", "down"),
        (".lora_up.weight", "up"),
        (".lora_A.weight", "down"),
        (".lora_B.weight", "up"),
        (".lora_A.default.weight", "down"),
        (".lora_B.default.weight", "up"),
        (".lora.down.weight", "down"),
        (".lora.up.weight", "up"),
        (".lokr_w1", "small"),
        (".lokr_w1_a", "small a"),
        (".lokr_w1_b", "small b"),
        (".lokr_w2", "large"),
        (".lokr_w2_a", "large a"),
        (".lokr_w2_b", "large b"),
        (".alpha", "alpha"),
    ];
    let (mut name, kind) = endings.iter().find_map(|(e, k)| Some((tensor.strip_suffix(e)?, *k)))?;
    for p in PREFIXES {
        name = name.strip_prefix(p).unwrap_or(name);
    }
    Some((flat(name), kind))
}

/// Which model a LoRA with these tensors and shapes is for, if it is one.
pub fn family_of(tensors: impl Iterator<Item = (String, Vec<usize>)>) -> Option<Family> {
    let tensors: Vec<(String, Vec<usize>)> = tensors.filter(|(n, _)| place(n).is_some()).collect();
    if tensors.iter().any(|(n, _)| place(n).is_some_and(|(name, _)| like_flux(&name))) {
        return klein_of(&tensors);
    }
    let (mut shared, mut foreign) = (false, false);
    for (tensor, shape) in tensors {
        let Some((name, kind)) = place(&tensor).filter(|(_, kind)| *kind != "alpha") else { continue };
        let [krea, qwen] = [Family::Krea2, Family::Qwen21].map(|f| names(f).contains_key(&name));
        match (krea, qwen) {
            (false, false) if moss_names().contains_key(&name) => return Some(Family::Moss),
            // Lumina 2 has the same names, and is 2304 wide.
            (false, false) if zimage_names().contains_key(&name) && !(kind == "down" && shape.last() == Some(&2304)) => return Some(Family::ZImage),
            (false, false) => {}
            (true, false) => return Some(Family::Krea2),
            (false, true) => return Some(Family::Qwen21),
            // Both have layers of this name, but not of this width.
            (true, true) => match shape[..] {
                [_, 6144] if kind == "down" => return Some(Family::Krea2),
                [_, 4096] if kind == "down" => return Some(Family::Qwen21),
                // The first Qwen Image, for one, or the few layers that are equal in both.
                [_, width] if kind == "down" => foreign |= width > 1024,
                _ => shared = true,
            },
        }
    }
    (shared && !foreign).then_some(Family::Krea2)
}

pub struct Layer {
    /// The official name, such as `blocks.3.attn.wq`.
    pub name: &'static str,
    /// At strength 1.
    pub change: Change,
}

/// Reads a whole file. Fails when part of it cannot be used, because a style
/// that is only half applied looks like a bad style.
pub fn open(path: &Path) -> Result<Vec<Layer>> {
    read(Weights::open(&[path])?)
}

pub fn read(mut w: Weights) -> Result<Vec<Layer>> {
    let all: Vec<String> = w.unused().map(String::from).collect();
    let Some(family) = family_of(all.iter().filter_map(|n| Some((n.clone(), w.shape(n)?)))) else {
        candle_core::bail!("this LoRA is for a model that the app does not know")
    };
    let mut layers: BTreeMap<&'static str, BTreeMap<&'static str, Tensor>> = BTreeMap::new();
    for tensor in &all {
        let Some((name, kind)) = place(tensor).and_then(|(name, kind)| Some((names(family).get(&name)?.as_str(), kind))) else {
            candle_core::bail!("this LoRA has a part the app does not know: {tensor}")
        };
        if layers.entry(name).or_default().insert(kind, w.take(tensor, DType::F32)?).is_some() {
            candle_core::bail!("this LoRA names {name} twice")
        }
    }
    layers
        .into_iter()
        .map(|(name, mut parts)| {
            let alpha = parts.remove("alpha").map(|a| a.flatten_all()?.get(0)?.to_scalar::<f32>()).transpose()?;
            let mut rank = None;
            // Either half of a LoKr may itself be a product.
            let mut half = |whole, a, b| -> Result<Option<Tensor>> {
                match (parts.remove(whole), parts.remove(a), parts.remove(b)) {
                    (Some(w), None, None) => Ok(Some(w)),
                    (None, Some(a), Some(b)) => {
                        rank = Some(b.dim(0)?);
                        a.matmul(&b).map(Some)
                    }
                    _ => Ok(None),
                }
            };
            let (small, large) = (half("small", "small a", "small b")?, half("large", "large a", "large b")?);
            let change = match (parts.remove("down"), parts.remove("up"), small, large) {
                (Some(down), Some(up), None, None) => {
                    rank = Some(down.dim(0)?);
                    Change::Product { down, up }
                }
                (None, None, Some(small), Some(large)) => Change::Kron { small, large },
                _ => candle_core::bail!("this LoRA has only part of {name}"),
            };
            // A huge alpha is a sign for "already included".
            let scale = match (alpha, rank) {
                (Some(a), Some(r)) if a < 1e6 => a as f64 / r as f64,
                _ => 1.0,
            };
            Ok(Layer { name, change: change.times(scale)? })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tells_klein_from_other_flux() {
        let family = |layers: &[(&str, usize, usize)]| {
            let all = layers.iter().flat_map(|(n, columns, rows)| [(format!("{n}.lora_A.weight"), vec![16, *columns]), (format!("{n}.lora_B.weight"), vec![*rows, 16])]);
            family_of(all.collect::<Vec<_>>().into_iter())
        };
        let klein = |w: usize| family(&[("diffusion_model.double_blocks.4.img_attn.qkv", w, 3 * w), ("diffusion_model.single_blocks.19.linear1", w, 9 * w), ("diffusion_model.single_blocks.0.linear2", 4 * w, w)]);
        assert_eq!((klein(3072), klein(4096), klein(6144)), (Some(Family::Klein4), Some(Family::Klein9), None));
        let diffusers = |w: usize| family(&[("transformer.transformer_blocks.0.attn.to_q", w, w), ("transformer.transformer_blocks.0.attn.add_q_proj", w, w), ("transformer.single_transformer_blocks.1.attn.to_qkv_mlp_proj", w, 9 * w)]);
        assert_eq!((diffusers(3072), diffusers(4096)), (Some(Family::Klein4), Some(Family::Klein9)));
        // FLUX.1 by its shapes, and by its many blocks. Then the first Qwen Image.
        assert_eq!(family(&[("diffusion_model.single_blocks.0.linear1", 3072, 21504)]), None);
        assert_eq!(family(&[("diffusion_model.double_blocks.18.img_attn.qkv", 3072, 9216)]), None);
        assert_eq!(family(&[("transformer_blocks.0.attn.add_q_proj", 3072, 3072), ("transformer_blocks.0.img_mlp.net.2", 12288, 3072)]), None);
        let lokr = [("lora_unet_single_blocks_3_linear1.lokr_w1", vec![4, 4]), ("lora_unet_single_blocks_3_linear1.lokr_w2_a", vec![9 * 1024, 8]), ("lora_unet_single_blocks_3_linear1.lokr_w2_b", vec![8, 1024])];
        assert_eq!(family_of(lokr.into_iter().map(|(n, s)| (n.to_string(), s))), Some(Family::Klein9));
    }

    #[test]
    fn klein_layers_have_one_name() {
        let names = names(Family::Klein9);
        for (theirs, ours) in [
            ("transformer_blocks.7.attn.to_out.0", "double_blocks.7.img_attn.proj"),
            ("transformer_blocks.7.ff_context.linear_out", "double_blocks.7.txt_mlp.2"),
            ("single_transformer_blocks.23.attn.to_out", "single_blocks.23.linear2"),
            ("double_blocks.0.txt_attn.qkv", "double_blocks.0.txt_attn.qkv"),
            ("x_embedder", "img_in"),
        ] {
            assert_eq!(names.get(&flat(theirs)).map(String::as_str), Some(ours));
        }
    }
}
