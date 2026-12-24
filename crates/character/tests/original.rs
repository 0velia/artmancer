//! Every prompt must be the one that Character Architect writes, word for word. The cases
//! come from tools/character.py; CHARACTER_CASES can name a larger file with more of them.

use std::collections::BTreeMap;

use character::{Order, Pick};
use serde::Deserialize;

#[derive(Deserialize)]
struct Case {
    seed: u64,
    given: BTreeMap<String, String>,
    text: String,
    guided: bool,
    real: bool,
    prompt: String,
}

#[test]
fn prompts_are_the_original_ones() {
    let path = std::env::var("CHARACTER_CASES").unwrap_or(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/cases.json").into());
    let cases: Vec<Case> = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let mut wrong = 0;
    for case in &cases {
        let picks = case.given.iter().map(|(k, v)| (k.clone(), if v == "Random" { Pick::Random } else { Pick::Fixed(v.clone()) })).collect();
        let order = Order { picks, seed: case.seed, guided: case.guided, real: case.real };
        let ours = order.prompt(&case.text);
        if ours != case.prompt {
            wrong += 1;
            if wrong <= 5 {
                let same = ours.chars().zip(case.prompt.chars()).take_while(|(a, b)| a == b).count().saturating_sub(40);
                let cut = |t: &str| t.chars().skip(same).take(220).collect::<String>();
                println!("seed {}\n  ours:     …{}\n  original: …{}", case.seed, cut(&ours), cut(&case.prompt));
            }
        }
    }
    assert_eq!(wrong, 0, "of {}", cases.len());
}
