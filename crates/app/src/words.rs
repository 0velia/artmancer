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

/// Words to stay away from, separated by commas, each with its weight: `(apple:1.4)` and
/// `apple:1.4` count 1.4 times the usual strength.
pub fn against(typed: &str, strength: f64) -> Vec<(String, f64)> {
    let mut found: Vec<(String, f64)> = Vec::new();
    let mut add = |words: &str, weight: f64| {
        for word in words.split(',').map(str::trim).filter(|w| !w.is_empty()) {
            if !found.iter().any(|(old, _)| old == word) {
                found.push((word.into(), strength * weight));
            }
        }
    };
    // Commas in brackets don't end an item.
    let mut depth = 0;
    let items = typed.split(|c| {
        depth = match c {
            '(' => depth + 1,
            ')' => (depth - 1).max(0),
            _ => depth,
        };
        c == ',' && depth == 0
    });
    for item in items.map(str::trim) {
        let inside = item.strip_prefix('(').and_then(|i| i.strip_suffix(')')).unwrap_or(item);
        match inside.rsplit_once(':').filter(|(words, number)| is_weight(words, number)) {
            Some((words, number)) => add(words, number.trim().parse().unwrap_or(1.0)),
            None => add(&plain(item), 1.0),
        }
    }
    found.retain(|(_, weight)| *weight > 0.0);
    found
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
    fn reads_what_to_stay_away_from() {
        let read = |typed| against(typed, 10.0).into_iter().map(|(w, n)| format!("{w} {n:.0}")).collect::<Vec<_>>().join("; ");
        assert_eq!(read("apple"), "apple 10");
        assert_eq!(read("(red apple:1.4), pear:0.5, , text"), "red apple 14; pear 5; text 10");
        assert_eq!(read("(apple, pear:1.2), apple"), "apple 12; pear 12");
        assert_eq!(read("a clock (at 12:30), apple:0"), "a clock (at 12:30) 10");
        assert_eq!(read(" , "), "");
    }

    #[test]
    fn other_brackets_stay() {
        for same in ["a clock (at 12:30)", "a film still (16:9)", "a sign (open: daily)", "(a cat", "a cat:1.4)", "<image_1> and a < b", "a note (chapter: 3)", ":) and (:", ""] {
            assert_eq!(plain(same), same);
        }
    }
}
