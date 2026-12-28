//! A linear layer whose weight may be compressed (GGUF types), may wait in main
//! memory until it is needed, and may have LoRAs on top.

use std::borrow::Cow;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use candle_core::quantized::{GgmlDType, QStorage, QTensor};
use candle_core::{DType, Device, Module, Result, Tensor};

use crate::laps::note;
use crate::weights::{Int8, Weights};

#[derive(Clone)]
pub enum Weight {
    Plain(Tensor),
    Quantized(Arc<QTensor>),
    /// The same Q8 bytes on an NVIDIA card, written out as bf16 for each product.
    Packed { blocks: Tensor, rows: usize, columns: usize },
    /// As in an int8 file, and multiplied in bytes.
    Int8(Arc<Int8>),
}

impl Weight {
    fn quantized_to(q: &QTensor, device: &Device) -> Result<Self> {
        let storage = QStorage::from_data(q.data()?, device, q.dtype())?;
        Ok(Weight::Quantized(Arc::new(QTensor::new(storage, q.shape().clone())?)))
    }

    fn packed_to(q: &QTensor, device: &Device) -> Result<Self> {
        let (rows, columns) = q.shape().dims2()?;
        let data: Cow<[u8]> = q.data()?;
        Ok(Weight::Packed { blocks: Tensor::from_slice(&data, data.len(), device)?, rows, columns })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Weight::Plain(w) => project(x, w),
            Weight::Quantized(q) => {
                let q = candle_core::quantized::QMatMul::from_arc(q.clone())?;
                q.forward(&x.to_dtype(DType::F32)?)?.to_dtype(x.dtype())
            }
            Weight::Packed { blocks, rows, columns } => {
                let w = flash::unpack(blocks, *rows, *columns)?;
                project(&x.to_dtype(DType::BF16)?, &w)?.to_dtype(x.dtype())
            }
            Weight::Int8(w) => {
                let (b, l, d) = x.dims3()?;
                let out_dtype = x.dtype();
                let rows = b * l;
                let x = x.to_dtype(DType::BF16)?.reshape((rows, d))?.contiguous()?;
                // The int8 GEMM tiles were chosen for a number of rows that is a
                // multiple of 16. Short batches (a 17-token prompt, for one) are
                // padded with zero rows and cut back, or CUTLASS reads and writes
                // outside its share.
                let padded = rows.div_ceil(16) * 16;
                let y = if padded > rows {
                    let pad = Tensor::zeros((padded - rows, d), DType::BF16, x.device())?;
                    let wide = Tensor::cat(&[&x, &pad], 0)?;
                    flash::int8::linear(&wide, &w.bytes, &w.scales, w.turned)?.narrow(0, 0, rows)?
                } else {
                    flash::int8::linear(&x, &w.bytes, &w.scales, w.turned)?
                };
                y.reshape((b, l, ()))?.to_dtype(out_dtype)
            }
        }
    }
}

/// Which ways to multiply with compressed weights are worth it on a card.
#[derive(Clone, Copy, Default)]
struct Ways {
    /// Write Q8 out and use NVIDIA's own product, and not candle's routine.
    unpack: bool,
    /// Multiply the bytes of int8 files as they are.
    int8: bool,
}

/// How far a way may be from the others. Rounding a layer to bytes costs about 1%,
/// and rounding what goes into it as much again.
const FAR: f32 = 0.03;

/// Tried once, on a layer and a picture of the usual size.
fn ways(device: &Device) -> Ways {
    static WAYS: OnceLock<Ways> = OnceLock::new();
    if !device.is_cuda() {
        return Ways::default();
    }
    *WAYS.get_or_init(|| {
        let mut ways = Ways::default();
        if let Err(e) = race(device, &mut ways) {
            note(format!("a way to multiply compressed layers does not work here: {e}"));
        }
        ways
    })
}

/// Sets what has won so far, also when a later one fails.
fn race(device: &Device, ways: &mut Ways) -> Result<()> {
    const SIDE: usize = 6144;
    let w = Tensor::randn(0f32, 1f32, (SIDE, SIDE), &Device::Cpu)?;
    let x = Tensor::randn(0f32, 1f32, (1, 4096, SIDE), device)?.to_dtype(DType::BF16)?;
    let time = |w: &Weight| -> Result<(f32, Tensor)> {
        w.forward(&x)?; // the first time also prepares things
        device.synchronize()?;
        let start = Instant::now();
        let y = w.forward(&x)?;
        device.synchronize()?;
        Ok((start.elapsed().as_secs_f32() * 1000.0, y))
    };
    let apart = |a: &Tensor, b: &Tensor| -> Result<f32> {
        let (a, b) = (a.to_dtype(DType::F32)?, b.to_dtype(DType::F32)?);
        let size = |t: &Tensor| t.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>();
        Ok(size(&(&a - &b)?)? / size(&a)?)
    };
    let q8 = QTensor::quantize(&w, GgmlDType::Q8_0)?;
    let as_it_is = Weight::quantized_to(&q8, device)?;
    let (mut best, y) = time(&as_it_is)?;
    let mut usual = as_it_is;
    match Weight::packed_to(&q8, device).and_then(|w| Ok((time(&w)?, w))) {
        Ok(((ms, unpacked), w)) => {
            let far = apart(&y, &unpacked)?;
            note(format!("a compressed layer: {best:.0} ms as it is, {ms:.0} ms unpacked, {:.2}% apart", far * 100.0));
            if far < FAR && ms < best {
                (ways.unpack, best, usual) = (true, ms, w);
            }
        }
        Err(e) => note(format!("unpacking weights does not work here: {e}")),
    }
    let int8_on_card = Weight::Int8(Arc::new(int8(&w)?.to_device(device)?));
    let (ms, bytes) = time(&int8_on_card)?;
    // Few and many rows are split differently, so they are tried too.
    let mut far = apart(&y, &bytes)?;
    drop((y, bytes));
    for x in [x.narrow(1, 0, 48)?, x.narrow(1, 0, 1111)?, Tensor::cat(&[&x, &x, &x], 1)?] {
        far = far.max(apart(&usual.forward(&x)?, &int8_on_card.forward(&x)?)?);
    }
    drop((x, usual, int8_on_card));
    // The longest rows, which end the feed-forward parts.
    let w = Tensor::randn(0f32, 1f32, (512, 16384), &Device::Cpu)?;
    let x = Tensor::randn(0f32, 1f32, (1, 2048, 16384), device)?.to_dtype(DType::BF16)?;
    let y = Weight::quantized_to(&QTensor::quantize(&w, GgmlDType::Q8_0)?, device)?.forward(&x)?;
    far = far.max(apart(&y, &Weight::Int8(Arc::new(int8(&w)?.to_device(device)?)).forward(&x)?)?);
    note(format!("a layer in int8: {ms:.1} ms against {best:.1} ms, {:.2}% apart", far * 100.0));
    ways.int8 = far < FAR && ms < best;
    Ok(())
}

/// Turned and rounded like the files for ComfyUI.
fn int8(w: &Tensor) -> Result<Int8> {
    let (rows, columns) = w.dims2()?;
    let (mut bytes, mut scales) = (Vec::with_capacity(rows * columns), Vec::with_capacity(rows));
    let mut small = vec![0i8; columns];
    for row in w.flatten_all()?.to_vec1::<f32>()?.chunks_exact_mut(columns) {
        scales.push(flash::int8::to_bytes(row, true, &mut small));
        bytes.extend(small.iter().map(|b| *b as u8));
    }
    Ok(Int8 { bytes: Tensor::from_vec(bytes, (rows, columns), &Device::Cpu)?, scales: Tensor::from_vec(scales, rows, &Device::Cpu)?, turned: true })
}

impl Int8 {
    fn to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self { bytes: self.bytes.to_device(device)?, scales: self.scales.to_device(device)?, turned: self.turned })
    }
}

/// What a LoRA adds to one weight, without ever writing the whole sum out.
#[derive(Clone)]
pub enum Change {
    /// `up x down`, the usual LoRA.
    Product { down: Tensor, up: Tensor },
    /// The Kronecker product of a small and a large matrix, called LoKr.
    Kron { small: Tensor, large: Tensor },
}

impl Change {
    /// Rows and columns of the weight it belongs to.
    fn shape(&self) -> Result<(usize, usize)> {
        Ok(match self {
            Change::Product { down, up } => {
                if down.dim(0)? != up.dim(1)? {
                    candle_core::bail!("the two halves of this LoRA do not fit: {:?} and {:?}", down.shape(), up.shape())
                }
                (up.dim(0)?, down.dim(1)?)
            }
            Change::Kron { small, large } => {
                let ((a, b), (c, d)) = (small.dims2()?, large.dims2()?);
                (a * c, b * d)
            }
        })
    }

    fn map(&self, f: impl Fn(&Tensor) -> Result<Tensor>) -> Result<Self> {
        Ok(match self {
            Change::Product { down, up } => Change::Product { down: f(down)?, up: f(up)? },
            Change::Kron { small, large } => Change::Kron { small: f(small)?, large: f(large)? },
        })
    }

    pub fn to(&self, device: &Device, dtype: DType) -> Result<Self> {
        self.map(|t| t.to_dtype(dtype)?.to_device(device))
    }

    pub fn times(&self, scale: f64) -> Result<Self> {
        Ok(match self {
            Change::Product { down, up } => Change::Product { down: down.clone(), up: (up * scale)? },
            Change::Kron { small, large } => Change::Kron { small: (small * scale)?, large: large.clone() },
        })
    }

    /// The same change for the taller weight that has this one's rows as part `part` of
    /// `of` equal parts. Queries, keys and values are one matrix in some files.
    pub fn within(&self, part: usize, of: usize) -> Result<Self> {
        let whole = |t: &Tensor| t.pad_with_zeros(0, part * t.dim(0)?, (of - 1 - part) * t.dim(0)?);
        Ok(match self {
            Change::Product { down, up } => Change::Product { down: down.clone(), up: whole(up)? },
            Change::Kron { small, large } => Change::Kron { small: whole(small)?, large: large.clone() },
        })
    }

    /// The other way around: only these rows of the change.
    pub fn only(&self, part: usize, of: usize) -> Result<Self> {
        let some = |t: &Tensor| -> Result<Tensor> {
            if t.dim(0)? % of != 0 {
                candle_core::bail!("this LoRA has {} rows for {of} layers, which cannot be divided", t.dim(0)?)
            }
            t.narrow(0, part * (t.dim(0)? / of), t.dim(0)? / of)?.contiguous()
        };
        Ok(match self {
            Change::Product { down, up } => Change::Product { down: down.clone(), up: some(up)? },
            Change::Kron { small, large } => Change::Kron { small: some(small)?, large: large.clone() },
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Change::Product { down, up } => project(&project(x, down)?, up),
            Change::Kron { small, large } => {
                let ((a, b), (c, d)) = (small.dims2()?, large.dims2()?);
                let (n, l, _) = x.dims3()?;
                let y = x.reshape((n * l * b, d))?.matmul(&large.t()?)?; // (.. b, c)
                let y = y.reshape((n * l, b, c))?.transpose(1, 2)?.contiguous()?.reshape((n * l * c, b))?;
                let y = y.matmul(&small.t()?)?; // (.. c, a)
                y.reshape((n * l, c, a))?.transpose(1, 2)?.contiguous()?.reshape((n, l, a * c))
            }
        }
    }
}

#[derive(Clone)]
pub struct Linear {
    weight: Weight,
    bias: Option<Tensor>,
    loras: Vec<Change>,
}

impl Linear {
    pub fn new(weight: Tensor, bias: Option<Tensor>) -> Self {
        Self { weight: Weight::Plain(weight), bias, loras: Vec::new() }
    }

    pub fn quantized(weight: QTensor) -> Self {
        Self { weight: Weight::Quantized(Arc::new(weight)), bias: None, loras: Vec::new() }
    }

    /// A compressed matrix, on the CPU: as it is if the file is int8 and `device` is
    /// fast with that, and Q8 otherwise.
    pub fn load(w: &mut Weights, name: &str, device: &Device) -> Result<Self> {
        // Always asked here, while the card has nothing else to do.
        if ways(device).int8 {
            if let Some(w) = w.take_int8(name)? {
                return Ok(Self::int8(w));
            }
        }
        Ok(Self::quantized(w.take_q8(name)?))
    }

    pub fn int8(weight: Int8) -> Self {
        Self { weight: Weight::Int8(Arc::new(weight)), bias: None, loras: Vec::new() }
    }

    pub fn with_bias(self, bias: Option<Tensor>) -> Self {
        Self { bias, ..self }
    }

    pub fn quantize(&mut self, dtype: GgmlDType) -> Result<()> {
        if let Weight::Plain(w) = &self.weight {
            self.weight = Weight::Quantized(Arc::new(QTensor::quantize(w, dtype)?));
        }
        Ok(())
    }

    /// Adds a LoRA beside the weight, so it also works on a compressed one.
    pub fn add_lora(&mut self, change: &Change, strength: f64) -> Result<()> {
        let weight = match &self.weight {
            Weight::Plain(w) => w.dims2()?,
            Weight::Quantized(w) => w.shape().dims2()?,
            Weight::Packed { rows, columns, .. } => (*rows, *columns),
            Weight::Int8(w) => w.bytes.dims2()?,
        };
        if change.shape()? != weight {
            candle_core::bail!("this LoRA is made for a layer of {:?}, but this one is {weight:?}", change.shape()?)
        }
        self.loras.push(change.times(strength)?);
        Ok(())
    }

    /// Bytes in the weight.
    pub fn size(&self) -> usize {
        match &self.weight {
            Weight::Plain(w) => w.elem_count() * w.dtype().size_in_bytes(),
            Weight::Quantized(q) => q.storage_size_in_bytes(),
            Weight::Packed { blocks, .. } => blocks.elem_count(),
            Weight::Int8(w) => w.bytes.elem_count(),
        }
    }

    pub fn clear_loras(&mut self) {
        self.loras.clear();
    }

    pub fn to_device(&self, device: &Device) -> Result<Self> {
        let weight = match &self.weight {
            Weight::Plain(w) => Weight::Plain(w.to_device(device)?),
            Weight::Quantized(q) if q.device().same_device(device) => Weight::Quantized(q.clone()),
            Weight::Quantized(q) if q.dtype() == GgmlDType::Q8_0 && ways(device).unpack => Weight::packed_to(q, device)?,
            Weight::Quantized(q) => Weight::quantized_to(q, device)?,
            Weight::Packed { blocks, rows, columns } => Weight::Packed { blocks: blocks.to_device(device)?, rows: *rows, columns: *columns },
            Weight::Int8(w) => Weight::Int8(Arc::new(w.to_device(device)?)),
        };
        let bias = self.bias.as_ref().map(|b| b.to_device(device)).transpose()?;
        let loras = self.loras.iter().map(|l| l.map(|t| t.to_device(device))).collect::<Result<_>>()?;
        Ok(Self { weight, bias, loras })
    }
}

/// `x` (batch, length, in) times the transposed weight, as one matrix product.
fn project(x: &Tensor, w: &Tensor) -> Result<Tensor> {
    let (b, l, d) = x.dims3()?;
    x.reshape((b * l, d))?.matmul(&w.t()?)?.reshape((b, l, w.dim(0)?))
}

impl Module for Linear {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut y = self.weight.forward(x)?;
        for l in &self.loras {
            y = (y + l.map(|t| t.to_dtype(x.dtype()))?.forward(x)?)?;
        }
        match &self.bias {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}
