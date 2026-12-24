//! Blocks of a model that is larger than the graphics card: all of them wait in main
//! memory, as many as fit have a copy on the card, and the others are copied for their
//! turn.

use std::cell::Cell;

use candle_core::{Device, Result, Tensor};

use crate::gpu;
use crate::laps::{lap, note};

pub trait Block: Sized {
    fn to_device(&self, device: &Device) -> Result<Self>;
    /// Bytes.
    fn size(&self) -> usize;
}

pub struct Stack<B> {
    /// In main memory.
    all: Vec<B>,
    /// Copies of the first ones on the card.
    awake: Vec<B>,
    resident: usize,
    device: Device,
    /// The least free memory seen on the card during the last step.
    lowest: Cell<Option<usize>>,
}

impl<B: Block> Stack<B> {
    pub fn new(all: Vec<B>, resident: usize, device: &Device) -> Self {
        Self { resident: resident.min(all.len()), all, awake: Vec::new(), device: device.clone(), lowest: Cell::new(None) }
    }

    /// How many blocks `wake` puts on the card.
    pub fn set_resident(&mut self, blocks: usize) {
        self.resident = blocks.min(self.all.len());
        self.awake.truncate(self.resident);
    }

    pub fn resident(&self) -> usize {
        self.resident
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.all.len()
    }

    /// The first one, in main memory.
    pub fn first(&self) -> Option<&B> {
        self.all.first()
    }

    /// Bytes in one block.
    pub fn block_size(&self) -> usize {
        self.all.first().map_or(0, B::size)
    }

    /// Keeps more or fewer blocks on the card, after what the last step needed.
    /// Windows does not refuse memory when the card is full. It uses main memory
    /// in its place, which is many times slower.
    /// `ignore` leaves all as it is, after a step that was not like the others.
    pub fn adapt(&mut self, ignore: bool) -> Result<()> {
        const SPARE: usize = 1_000_000_000;
        let (Some(free), size) = (self.lowest.take(), self.block_size().max(1)) else { return Ok(()) };
        if ignore {
            return Ok(());
        }
        let before = self.resident;
        if free < SPARE {
            self.set_resident(before.saturating_sub((SPARE - free).div_ceil(size)));
        } else {
            self.set_resident(before + (free - SPARE) / size);
        }
        if self.resident != before {
            note(format!("{:.1} GB was free at the fullest moment: {before} blocks on the GPU, now {}", free as f64 / 1e9, self.resident));
        }
        // `wake` before the next step brings the new ones: there, a full card is no
        // reason to give up.
        self.device.synchronize()
    }

    /// Fills the card.
    pub fn wake(&mut self) -> Result<()> {
        while self.awake.len() < self.resident {
            self.awake.push(self.all[self.awake.len()].to_device(&self.device)?);
        }
        Ok(())
    }

    pub fn sleep(&mut self) {
        self.awake.clear();
    }

    /// Those in main memory, to change them. The copies would miss it, so they go.
    pub fn all_mut(&mut self) -> &mut [B] {
        self.sleep();
        &mut self.all
    }

    /// Sends `x` through all blocks, or all but one.
    pub fn run(&self, mut x: Tensor, skip: Option<usize>, forward: impl Fn(&B, &Tensor) -> Result<Tensor>) -> Result<Tensor> {
        for (i, block) in self.all.iter().enumerate().filter(|(i, _)| Some(*i) != skip) {
            x = match self.awake.get(i) {
                Some(copy) => forward(copy, &x)?,
                None => {
                    lap("the rest")?;
                    let copy = block.to_device(&self.device)?;
                    lap("copying from main memory")?;
                    forward(&copy, &x)?
                }
            };
            // Memory that was used and is free again counts as used until the
            // step ends, so this also sees the peaks inside the block.
            if let Some((free, _)) = gpu::memory(&self.device) {
                self.lowest.set(Some(self.lowest.get().map_or(free, |l| l.min(free))));
            }
        }
        Ok(x)
    }
}
