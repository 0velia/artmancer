//! Compares with the tokenizer ComfyUI uses, run by tools/make_tokenizer.py.

use krea2::text::Prompts;

#[test]
fn prompts_split_the_same() -> candle_core::Result<()> {
    let tokens: serde_json::Value = serde_json::from_str(include_str!("data/tokens.json")).expect("test data");
    let prompts = Prompts::new()?;
    for t in tokens.as_array().expect("a list") {
        let (ids, cut) = prompts.encode(t["prompt"].as_str().expect("text"), &[])?;
        let expected: Vec<u32> = serde_json::from_value(t["ids"].clone()).expect("numbers");
        // 34 tokens of instructions before the prompt, 5 after it.
        assert_eq!(ids[34..ids.len() - 5], expected);
        assert!(!cut);
    }
    let (ids, cut) = prompts.encode(&"mouse ".repeat(900), &[])?;
    assert!(cut && ids.len() == 512 + 34);
    Ok(())
}

/// The skipped part is all of the system message, as in the official script.
#[test]
fn qwen21_gets_its_own_instructions() -> candle_core::Result<()> {
    let prompts = Prompts::new()?;
    let (ids, skip, cut) = prompts.for_qwen21("a cat", &[])?;
    let whole = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\na cat<|im_end|>\n<|im_start|>assistant\n";
    assert_eq!(ids, prompts.ids(whole)?);
    assert_eq!(ids.iter().enumerate().filter(|(_, t)| **t == 151644).nth(1).map(|(i, _)| i), Some(skip));
    assert!(!cut && prompts.for_qwen21(&"mouse ".repeat(1500), &[])?.2);
    assert_eq!(prompts.for_qwen21("", &[])?.0, prompts.for_qwen21(" ", &[])?.0);
    // Pictures to edit come before the words, which keep their full length.
    let (seeing, same, cut) = prompts.for_qwen21("a cat", &[1500, 4])?;
    let text = format!("<|im_start|>user\n<image1><|vision_start|>{}<|vision_end|> <image2><|vision_start|><|image_pad|><|image_pad|><|image_pad|><|image_pad|><|vision_end|>a cat<|im_end|>\n<|im_start|>assistant\n", "<|image_pad|>".repeat(1500));
    assert!(same == skip && !cut);
    assert_eq!(seeing[skip..], prompts.ids(&text)?);
    Ok(())
}

#[test]
fn so_do_those_of_qwen35() -> candle_core::Result<()> {
    let tokens: serde_json::Value = serde_json::from_str(include_str!("data/tokens-qwen35.json")).expect("test data");
    let prompts = Prompts::qwen35()?;
    for t in tokens.as_array().expect("a list") {
        let expected: Vec<u32> = serde_json::from_value(t["ids"].clone()).expect("numbers");
        assert_eq!(prompts.ids(t["prompt"].as_str().expect("text"))?, expected);
    }
    Ok(())
}

#[test]
fn finds_words_in_a_prompt() -> candle_core::Result<()> {
    let prompts = Prompts::new()?;
    let style = "A loose watercolor painting, 夜 café";
    for before in ["", "Yes: "] {
        let prompt = format!("{before}{style}, showing a cat");
        let place = prompts.place(&prompt, &[], style)?.expect("it is there");
        let ids = prompts.encode(&prompt, &[])?.0[34..].to_vec();
        assert_eq!(ids[place], prompts.ids(&format!("{}{style}", if before.is_empty() { "" } else { " " }))?);
    }
    // For Qwen Image 2.1, with and without a picture before the words.
    for seen in [&[][..], &[6], &[6, 9]] {
        let prompt = format!("{style}, showing a cat");
        let place = prompts.place_qwen21(&prompt, seen, style)?.expect("it is there");
        let (ids, skip, _) = prompts.for_qwen21(&prompt, seen)?;
        assert_eq!(ids[skip..][place], prompts.ids(style)?);
    }
    assert!(prompts.place("a cat", &[], style)?.is_none() && prompts.place("a cat", &[], "")?.is_none());
    assert!(prompts.place(&format!("{}{style}", "mouse ".repeat(900)), &[], style)?.is_none(), "cut off");
    Ok(())
}

/// Two pictures in front of the prompt, as ComfyUI's encoder for Krea 2 gets them.
#[test]
fn pictures_stand_before_the_prompt() -> candle_core::Result<()> {
    let prompts = Prompts::new()?;
    let (plain, _) = prompts.encode("a red hat", &[])?;
    let (ids, cut) = prompts.encode("a red hat", &[3, 2])?;
    let (start, picture, end) = (151652, 151655, 151653);
    assert!(!cut);
    assert_eq!(ids[..34], plain[..34]);
    assert_eq!(ids[34..43], [start, picture, picture, picture, end, start, picture, picture, end]);
    assert_eq!(ids[43..], plain[34..]);
    let (without, with) = (prompts.place("a red hat", &[], "red hat")?.expect("there"), prompts.place("a red hat", &[3, 2], "red hat")?.expect("there"));
    assert_eq!(with, without.start + 9..without.end + 9);
    // They take nothing away from a long prompt.
    let long = "mouse ".repeat(900);
    assert_eq!(prompts.encode(&long, &[300])?.0.len(), prompts.encode(&long, &[])?.0.len() + 302);
    Ok(())
}
