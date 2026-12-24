//! One line to read while a model loads. They laugh about what everyone went through with
//! nodes and packages, never about the people who made them.

const QUIPS: [&str; 26] = [
    // The first three are Ovelia's.
    "Fixing one will break two. Not here.",
    "My heart still races before I type git pull.",
    "You know what they say about seeds: you reap what you sow.",
    "No git pull was needed for this image.",
    "Requirements: you, and a graphics card.",
    "pip install patience: already satisfied.",
    "Your other nodes are fine. We checked. There are none.",
    "Nothing was updated while you slept.",
    "Dependency war: we stayed home.",
    "It worked yesterday. It works today.",
    "Your heart rate is normal.",
    "Red text not included.",
    "Still works tomorrow.",
    "0 nodes. 0 missing nodes.",
    "The folder is the box.",
    "Requirements: already satisfied.",
    "No spaghetti was tangled for this image.",
    "Somewhere, a workflow just lost a node.",
    "Two packages walk into a bar. They need different bars.",
    "Restart required? No. Just sit there.",
    "Missing custom nodes: 0. Missing coffee: maybe.",
    "Which Python? None Python.",
    "Import successful. There was nothing to import.",
    "You will not find a .venv here. Go on, look.",
    "You may unclench now.",
    "This line has no dependencies.",
];
/// Seconds that each one stays: a large model has time for a few.
const STAYS: f64 = 7.0;

/// The line for this moment. `start` says which one comes first.
pub fn at(start: u32, seconds: f64) -> &'static str {
    // Seven has no divisor in common with their number, so all of them come before one returns,
    // and never in the order of the list.
    QUIPS[(start as usize % QUIPS.len() + (seconds / STAYS) as usize * 7) % QUIPS.len()]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_of_them_have_their_turn() {
        let mut seen: Vec<_> = (0..QUIPS.len()).map(|i| at(u32::MAX, i as f64 * STAYS + 0.1)).collect();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), QUIPS.len());
    }
}
