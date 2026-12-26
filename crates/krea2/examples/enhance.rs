//! Shows what Enhance prompt makes of some ideas, each with three seeds.
//!
//!     enhance <text encoder> <words to avoid, or ""> <what else to know, or ""> <idea>...

use candle_core::{Device, Result};
use krea2::{gpu, write};

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [text, avoid, more, ideas @ ..] = a.as_slice() else {
        candle_core::bail!("more arguments are needed, see the top of examples/enhance.rs")
    };
    let device = if cfg!(feature = "cuda") { gpu::open()? } else { Device::Cpu };
    for idea in ideas {
        println!("\nIDEA: {idea}");
        for seed in 1..=3 {
            let made = write::enhance(&[text.into()], None, write::USUAL_WORDS, idea, avoid, more, None, seed, &device, |_| true)?;
            println!("\n{seed}: {}", made.expect("never stopped").text);
        }
    }
    Ok(())
}
