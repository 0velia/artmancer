//! Prompts made for ComfyUI say how much words count, such as `(red scarf:1.4)`. None of
//! the app's models know that, and those that write text put it into the image as it is.

/// The prompt without such weights and without LoRAs in angle brackets. Other brackets stay.
pub fn plain(prompt: &str) -> String {
    let mut new = String::with_capacity(prompt.len());
    // Where the brackets that are still open begin in `new`.
    let mut open = Vec::new();
    let mut rest = prompt;
    while let Some(c) = rest.chars().next() {
        if c == '<' {
            if let Some(after) = after_lora(rest) {
                rest = after;
                continue;
            }
        }
        rest = &rest[c.len_utf8()..];
        match c {
            // The way to write brackets that are not meant for ComfyUI.
            '\\' if rest.starts_with(['(', ')']) => {
                new.push_str(&rest[..1]);
                rest = &rest[1..];
                continue;
            }
            '(' => open.push(new.len()),
            ')' => {
                let start = open.pop();
                if let Some((start, words)) = start.and_then(|s| Some((s, new[s + 1..].rsplit_once(':').filter(|(w, n)| is_weight(w, n))?.0.to_string()))) {
                    new.truncate(start);
                    new += &words;
                    continue;
                }
            }
            _ => {}
        }
        new.push(c);
    }
    new
}

/// Not the end of a time or of a shape, as in `(at 12:30)` and `(wide, 16:9)`.
fn is_weight(words: &str, number: &str) -> bool {
    let digits = number.trim();
    let is_number = !digits.is_empty() && digits.chars().all(|c| c.is_ascii_digit() || c == '.') && digits.parse::<f32>().is_ok_and(|n| n <= 10.0);
    let clear = digits.contains('.') || (digits == number && !words.ends_with(|c: char| c.is_ascii_digit()));
    is_number && clear && words.contains(char::is_alphabetic)
}

/// What comes after `<lora:name:0.8>`, if it starts with that.
fn after_lora(text: &str) -> Option<&str> {
    let (tag, after) = text.split_once('>')?;
    let kind = tag[1..].split_once(':')?.0.to_ascii_lowercase();
    ["lora", "lyco", "hypernet"].contains(&kind.as_str()).then_some(after)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_go_and_their_words_stay() {
        for (typed, meant) in [
            ("a cat, (detailed text:1.4), on a roof", "a cat, detailed text, on a roof"),
            ("((red:1.2) scarf:0.8) and (blue: 1.1) hat", "red scarf and blue hat"),
            ("(score_9:1.2), (glow:2)", "score_9, glow"),
            ("a cat <lora:film_look:0.8>on a roof", "a cat on a roof"),
            (r"Ann \(from Kent\), (smiling (a little):1.1)", "Ann (from Kent), smiling (a little)"),
            ("(été:1.3) é", "été é"),
        ] {
            assert_eq!(plain(typed), meant);
        }
    }

    #[test]
    fn other_brackets_stay() {
        for same in ["a clock (at 12:30)", "a film still (16:9)", "a sign (open: daily)", "(a cat", "a cat:1.4)", "<image_1> and a < b", "a note (chapter: 3)", ":) and (:", ""] {
            assert_eq!(plain(same), same);
        }
    }
}
