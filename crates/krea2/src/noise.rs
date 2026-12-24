//! The starting noise that PyTorch makes on the CPU for a seed. ComfyUI makes
//! its noise this way, so the same seed gives the same picture here.

const N: usize = 624;
const M: usize = 397;

/// The Mersenne Twister, seeded as `torch.manual_seed` does.
struct Twister {
    state: [u32; N],
    next: usize,
}

impl Twister {
    fn new(seed: u64) -> Self {
        let mut state = [0u32; N];
        state[0] = seed as u32; // torch keeps the low 32 bits
        for i in 1..N {
            let last = state[i - 1];
            state[i] = 1812433253u32.wrapping_mul(last ^ (last >> 30)).wrapping_add(i as u32);
        }
        Self { state, next: N }
    }

    fn u32(&mut self) -> u32 {
        if self.next == N {
            for i in 0..N {
                let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % N] & 0x7fff_ffff);
                let odd = if y & 1 == 1 { 0x9908_b0df } else { 0 };
                self.state[i] = self.state[(i + M) % N] ^ (y >> 1) ^ odd;
            }
            self.next = 0;
        }
        let mut y = self.state[self.next];
        self.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// In [0, 1), with 24 random bits.
    fn uniform(&mut self) -> f32 {
        (self.u32() & 0x00ff_ffff) as f32 / 16_777_216.0
    }
}

fn box_muller(block: &mut [f32]) {
    for i in 0..8 {
        let radius = (-2.0 * (1.0 - block[i]).ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * block[i + 8];
        block[i] = radius * theta.cos();
        block[i + 8] = radius * theta.sin();
    }
}

/// `count` even random numbers in [0, 1).
pub fn uniform(seed: u64, count: usize) -> Vec<f32> {
    let mut rng = Twister::new(seed);
    (0..count).map(|_| rng.uniform()).collect()
}

/// `torch.randn(count, generator=torch.manual_seed(seed))` for 16 values or more.
pub fn torch_randn(seed: u64, count: usize) -> Vec<f32> {
    assert!(count >= 16, "PyTorch uses another method below 16 values");
    let mut rng = Twister::new(seed);
    let mut out: Vec<f32> = (0..count).map(|_| rng.uniform()).collect();
    out.chunks_exact_mut(16).for_each(box_muller);
    if !count.is_multiple_of(16) {
        let tail = &mut out[count - 16..];
        tail.iter_mut().for_each(|v| *v = rng.uniform());
        box_muller(tail);
    }
    out
}
