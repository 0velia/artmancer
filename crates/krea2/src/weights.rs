//! Tensors by name, from a safetensors file that is read piece by piece or from
//! memory. Files made for ComfyUI may hold compressed weights (fp8, int8, nvfp4, mxfp8); they
//! come out as ordinary numbers.

use std::cell::Cell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::time::{Duration, Instant};

use candle_core::quantized::{GgmlDType, QStorage, QTensor};
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Error, Result, Tensor};
use half::{bf16, f16};
use safetensors::tensor::TensorView;
use safetensors::Dtype;
use serde_json::Value;

enum Source {
    Memory(HashMap<String, Tensor>),
    File(File),
}

struct File {
    /// What people call it, for messages.
    called: String,
    tensors: MmapedSafetensors,
    /// Put before the model's own names in checkpoint files.
    prefix: &'static str,
    /// How a compressed layer was made, by its name with the prefix.
    layers: HashMap<String, Value>,
    /// Each opened `HANDS` times, because Windows lets one opened file do one thing at a time.
    files: Vec<Vec<std::fs::File>>,
    /// Bytes per second of the last large tensor.
    speed: Cell<f64>,
    /// Which file each tensor is in, where it starts there, and its length.
    places: HashMap<String, (usize, u64, usize)>,
}

/// So many threads read a large tensor that Windows still has in memory, where one
/// spends its time on copying. A hard disk would only have to jump between them.
const HANDS: usize = 4;
const LARGE: usize = 8 << 20;
const FAST: f64 = 0.5e9;

/// Where the time went.
#[derive(Clone, Copy, Default)]
pub struct LoadTime {
    pub reading: Duration,
    pub converting: Duration,
}

/// A matrix as its int8 file has it.
pub struct Int8 {
    /// Signed, but kept as u8: (rows, columns).
    pub bytes: Tensor,
    /// One for each row.
    pub scales: Tensor,
    /// Turned in groups of `flash::int8::GROUP` (ConvRot).
    pub turned: bool,
}

pub struct Weights {
    source: Source,
    unused: BTreeSet<String>,
    /// The names of what was taken, with `#` for their numbers.
    kinds: HashSet<String>,
    pub time: LoadTime,
}

/// In checkpoints that hold several models, only what follows these is read.
const PREFIXES: [&str; 2] = ["model.diffusion_model.", "diffusion_model."];
/// Which way of calculating attention ComfyUI should take. It holds no weights, and
/// this app chooses its own way.
const ATTENTION: &str = ".comfy_attention.config";
/// Left over from Krea 2's training: some of its files have them, but no image is made with them.
const LEFTOVERS: [&str; 2] = ["last.down.weight", "last.up.weight"];
/// Notes about a compressed weight, beside it in the file.
const NOTES: [&str; 6] = ["comfy_quant", "weight_scale", "weight_scale_2", "scale_weight", "input_scale", "scale_input"];

impl From<HashMap<String, Tensor>> for Weights {
    fn from(map: HashMap<String, Tensor>) -> Self {
        Self { unused: map.keys().cloned().collect(), kinds: HashSet::new(), source: Source::Memory(map), time: LoadTime::default() }
    }
}

impl Weights {
    pub fn open(files: &[impl AsRef<Path>]) -> Result<Self> {
        for f in files {
            crate::laps::doing(&format!("opening {}", f.as_ref().file_name().unwrap_or_default().to_string_lossy()));
        }
        let (mut layers, mut opened, mut places) = (HashMap::new(), Vec::new(), HashMap::new());
        for (i, f) in files.iter().enumerate() {
            let (header, start) = header_and_size(f.as_ref())?;
            layers.extend(listed_layers(&header)?);
            for (name, about) in header.as_object().into_iter().flatten() {
                if let (Some(a), Some(b)) = (about["data_offsets"][0].as_u64(), about["data_offsets"][1].as_u64()) {
                    places.insert(name.clone(), (i, start + a, (b - a) as usize));
                }
            }
            opened.push((0..HANDS).map(|_| std::fs::File::open(f)).collect::<std::io::Result<Vec<_>>>()?);
        }
        // Safety: the files must not change while they are being read.
        let tensors = unsafe { MmapedSafetensors::multi(files)? };
        let names: Vec<String> = tensors.tensors().into_iter().map(|(n, _)| n).collect();
        for layer in names.iter().filter_map(|n| n.strip_suffix(".comfy_quant")) {
            let note = tensors.get(&format!("{layer}.comfy_quant"))?;
            layers.insert(layer.to_string(), serde_json::from_slice(note.data()).map_err(Error::wrap)?);
        }
        let prefix = PREFIXES.into_iter().find(|p| names.iter().any(|n| n.starts_with(p))).unwrap_or("");
        // Some files have the prefix in the names of their tensors, but not in the list.
        let short: Vec<_> = layers.iter().filter(|(n, _)| !n.starts_with(prefix)).map(|(n, how)| (format!("{prefix}{n}"), how.clone())).collect();
        for (name, how) in short {
            layers.entry(name).or_insert(how);
        }
        // Others say it only in the file's name.
        let turned = files.iter().any(|f| f.as_ref().to_string_lossy().to_lowercase().contains("int8_convrot"));
        for layer in names.iter().filter_map(|n| n.strip_suffix(".weight_scale")).filter(|_| turned) {
            let int8 = tensors.get(&format!("{layer}.weight")).is_ok_and(|t| t.dtype() == Dtype::I8);
            if int8 && !layers.contains_key(layer) {
                layers.insert(layer.to_string(), serde_json::json!({"format": "int8_tensorwise", "convrot": true}));
            }
        }
        let called = files.first().and_then(|f| f.as_ref().file_name()).unwrap_or_default().to_string_lossy().into_owned();
        let unused = names
            .iter()
            .filter_map(|n| n.strip_prefix(prefix))
            .filter(|n| *n != "scaled_fp8" && !LEFTOVERS.contains(n) && !n.ends_with(ATTENTION) && !NOTES.contains(&n.rsplit('.').next().unwrap_or(n)))
            .map(String::from)
            .collect();
        Ok(Self { unused, kinds: HashSet::new(), source: Source::File(File { called, tensors, prefix, layers, files: opened, speed: Cell::new(0.0), places }), time: LoadTime::default() })
    }

    pub fn has(&self, name: &str) -> bool {
        self.unused.contains(name)
    }

    pub fn shape(&self, name: &str) -> Option<Vec<usize>> {
        match &self.source {
            Source::Memory(m) => m.get(name).map(|t| t.dims().to_vec()),
            Source::File(f) => {
                let name = format!("{}{name}", f.prefix);
                f.tensors.get(&name).ok().map(|t| f.unpacked_shape(&name, &t))
            }
        }
    }

    /// On the CPU.
    pub fn take(&mut self, name: &str, dtype: DType) -> Result<Tensor> {
        self.tick(name)?;
        match &mut self.source {
            Source::Memory(m) => m.remove(name).expect("listed").to_dtype(dtype),
            Source::File(f) => f.load(name, &mut self.time)?.to_dtype(dtype),
        }
    }

    /// A matrix as Q8, on the CPU.
    pub fn take_q8(&mut self, name: &str) -> Result<QTensor> {
        if let Source::File(f) = &self.source {
            if self.unused.remove(name) {
                self.kinds.insert(kind(name));
                return f.load_q8(name, &mut self.time);
            }
        }
        QTensor::quantize(&self.take(name, DType::F32)?, GgmlDType::Q8_0)
    }

    /// A matrix as it is in an int8 file, on the CPU. `None` if it is something else,
    /// or nothing that `flash::int8` takes.
    pub fn take_int8(&mut self, name: &str) -> Result<Option<Int8>> {
        let Source::File(f) = &self.source else { return Ok(None) };
        if !self.unused.contains(name) {
            return Ok(None);
        }
        let int8 = f.load_int8(name, &mut self.time)?;
        if int8.is_some() {
            self.tick(name)?;
        }
        Ok(int8)
    }

    fn tick(&mut self, name: &str) -> Result<()> {
        if !self.unused.remove(name) {
            candle_core::bail!("the model file has no {name}")
        }
        self.kinds.insert(kind(name));
        Ok(())
    }

    /// Fails if a part is left that is unlike all that were taken so far, apart from the
    /// numbers in their names. After the first block this tells within a second what
    /// would otherwise come out once the whole file was read. Names that start with one
    /// of `later` are left for later.
    pub fn nothing_new(&self, later: &[&str]) -> Result<()> {
        match self.unused().find(|n| !later.iter().any(|l| n.starts_with(l)) && !self.kinds.contains(&kind(n))) {
            Some(name) => candle_core::bail!("the model file has parts this app does not know, such as {name}"),
            None => Ok(()),
        }
    }

    pub fn unused(&self) -> impl Iterator<Item = &str> {
        self.unused.iter().map(String::as_str)
    }
}

/// `layers.12.norm1.weight` becomes `layers.#.norm1.weight`.
fn kind(name: &str) -> String {
    let parts: Vec<_> = name.split('.').map(|p| if p.bytes().all(|b| b.is_ascii_digit()) { "#" } else { p }).collect();
    parts.join(".")
}

/// What a safetensors file says about itself at its start.
pub fn header(path: &Path) -> Result<Value> {
    Ok(header_and_size(path)?.0)
}

/// Also says where the tensors start.
fn header_and_size(path: &Path) -> Result<(Value, u64)> {
    let mut file = std::fs::File::open(path)?;
    let mut size = [0; 8];
    file.read_exact(&mut size)?;
    let size = u64::from_le_bytes(size);
    // The format allows 100 MB. More is another kind of file, or a broken one.
    if size > file.metadata()?.len().min(100_000_000) {
        candle_core::bail!("{} is not a whole safetensors file", path.display())
    }
    let mut header = vec![0; size as usize];
    file.read_exact(&mut header)?;
    Ok((serde_json::from_slice(&header).map_err(Error::wrap)?, 8 + size))
}

/// The compressed layers listed in the file's header, if any.
fn listed_layers(header: &Value) -> Result<HashMap<String, Value>> {
    let Some(list) = header["__metadata__"]["_quantization_metadata"].as_str() else { return Ok(HashMap::new()) };
    let mut list: Value = serde_json::from_str(list).map_err(Error::wrap)?;
    serde_json::from_value(list["layers"].take()).map_err(Error::wrap)
}

impl File {
    fn load(&self, name: &str, time: &mut LoadTime) -> Result<Tensor> {
        let name = format!("{}{name}", self.prefix);
        let view = self.tensors.get(&name)?;
        let how = self.packed(&name, &view)?;
        let start = Instant::now();
        // Reading a file page by page through memory is slow on Windows.
        let bytes = self.bytes(&name)?;
        time.reading += start.elapsed();
        let start = Instant::now();
        let tensor = match (how, view.dtype()) {
            (Some(how), _) => expand(&bytes, &self.unpacked_shape(&name, &view), &how),
            (None, Dtype::F32 | Dtype::F16 | Dtype::BF16) => Tensor::from_raw_buffer(&bytes, view.dtype().try_into()?, view.shape(), &Device::Cpu),
            (None, _) => self.tensors.load(&name, &Device::Cpu),
        };
        time.converting += start.elapsed();
        tensor
    }

    /// Straight to Q8, without the whole weight as numbers in between.
    fn load_q8(&self, name: &str, time: &mut LoadTime) -> Result<QTensor> {
        let name = format!("{}{name}", self.prefix);
        let view = self.tensors.get(&name)?;
        let how = match (self.packed(&name, &view)?, view.dtype()) {
            (Some(how), _) => how,
            (None, Dtype::BF16) => Packed::plain(Numbers::Bf16),
            (None, Dtype::F16) => Packed::plain(Numbers::F16),
            (None, Dtype::F32) => Packed::plain(Numbers::F32),
            (None, other) => candle_core::bail!("{name} has the unexpected type {other:?}"),
        };
        let start = Instant::now();
        // Reading a file page by page through memory is slow on Windows.
        let bytes = self.bytes(&name)?;
        time.reading += start.elapsed();
        let start = Instant::now();
        let q8 = squeeze(&bytes, &self.unpacked_shape(&name, &view), &how)?;
        time.converting += start.elapsed();
        Ok(q8)
    }

    fn load_int8(&self, name: &str, time: &mut LoadTime) -> Result<Option<Int8>> {
        let name = format!("{}{name}", self.prefix);
        let view = self.tensors.get(&name)?;
        let (Some(Packed { numbers: Numbers::Int8, mut scale, group, .. }), &[rows, columns]) = (self.packed(&name, &view)?, view.shape()) else { return Ok(None) };
        if !flash::int8::fits(columns, group) {
            return Ok(None);
        }
        let start = Instant::now();
        let bytes = Tensor::from_vec(self.bytes(&name)?, (rows, columns), &Device::Cpu)?;
        time.reading += start.elapsed();
        if scale.len() == 1 {
            scale = vec![scale[0]; rows];
        }
        Ok(Some(Int8 { bytes, scales: Tensor::from_vec(scale, rows, &Device::Cpu)?, turned: group > 0 }))
    }

    fn bytes(&self, name: &str) -> Result<Vec<u8>> {
        let Some((file, start, len)) = self.places.get(name) else { candle_core::bail!("the model file has no {name}") };
        let (files, mut bytes) = (&self.files[*file], vec![0; *len]);
        let read = |mut file: &std::fs::File, at: u64, part: &mut [u8]| {
            file.seek(SeekFrom::Start(at))?;
            file.read_exact(part)
        };
        let begin = Instant::now();
        if *len < LARGE || self.speed.get() < FAST {
            read(&files[0], *start, &mut bytes)?;
        } else {
            let each = len.div_ceil(HANDS);
            std::thread::scope(|s| {
                let parts = files.iter().zip(bytes.chunks_mut(each)).enumerate();
                let hands: Vec<_> = parts.map(|(i, (file, part))| s.spawn(move || read(file, start + (i * each) as u64, part))).collect();
                hands.into_iter().try_for_each(|h| h.join().expect("reading does not panic"))
            })?;
        }
        if *len >= LARGE {
            self.speed.set(*len as f64 / begin.elapsed().as_secs_f64().max(1e-9));
        }
        Ok(bytes)
    }

    /// How a compressed weight becomes numbers, or `None` for an ordinary one.
    fn packed(&self, name: &str, view: &TensorView) -> Result<Option<Packed>> {
        let layer = name.strip_suffix(".weight").unwrap_or(name);
        let how = if layer.len() < name.len() { self.layers.get(layer) } else { None };
        let format = how.map(|h| h["format"].as_str().unwrap_or("unnamed"));
        Ok(Some(match (format, view.dtype()) {
            (Some("float8_e4m3fn"), Dtype::F8_E4M3 | Dtype::U8) | (None, Dtype::F8_E4M3) => {
                let scale = match self.scale(layer, "weight_scale")? {
                    Some(s) => Some(s),
                    None => self.scale(layer, "scale_weight")?,
                };
                let scale = one_or_per_row(scale.unwrap_or_else(|| vec![1.0]), view, name)?;
                Packed { numbers: Numbers::fp8(), scale, group: 0, blocks: None }
            }
            (Some("int8_tensorwise"), Dtype::I8) => {
                let Some(scale) = self.scale(layer, "weight_scale")? else { candle_core::bail!("{name} has no scale") };
                let scale = one_or_per_row(scale, view, name)?;
                let how = how.expect("has a format");
                let setting = |key: &str| how.get(key).or_else(|| how["params"].get(key));
                let turned = setting("convrot").and_then(Value::as_bool).unwrap_or(false);
                let group = if turned { setting("convrot_groupsize").and_then(Value::as_u64).unwrap_or(256) as usize } else { 0 };
                if turned && (!is_power_of_four(group) || view.shape().last().is_none_or(|n| n % group != 0)) {
                    candle_core::bail!("{name} is turned in groups of {group}, which does not fit {:?}", view.shape())
                }
                Packed { numbers: Numbers::Int8, scale, group, blocks: None }
            }
            (Some("nvfp4"), Dtype::U8) => {
                let Some(scale) = self.scale(layer, "weight_scale_2")?.filter(|s| s.len() == 1) else { candle_core::bail!("{name} has no scale") };
                let blocks = self.block_scales(name, layer, view, 16, fp8)?;
                Packed { numbers: Numbers::Fp4, scale, group: 0, blocks: Some(blocks) }
            }
            (Some("mxfp8"), Dtype::F8_E4M3 | Dtype::U8) => {
                let blocks = self.block_scales(name, layer, view, 32, |b| 2f32.powi(b as i32 - 127))?;
                Packed { numbers: Numbers::fp8(), scale: vec![1.0], group: 0, blocks: Some(blocks) }
            }
            (Some(other), _) => candle_core::bail!("{} is compressed as {other}, which this app cannot read yet", self.called),
            (None, Dtype::I8) => candle_core::bail!("{name} is compressed, but {} does not say how", self.called),
            (None, _) => return Ok(None),
        }))
    }

    /// The shape of a weight as numbers: nvfp4 has two of them in a byte.
    fn unpacked_shape(&self, name: &str, view: &TensorView) -> Vec<usize> {
        let mut shape = view.shape().to_vec();
        let packed = name.strip_suffix(".weight").and_then(|l| self.layers.get(l)).is_some_and(|how| how["format"] == "nvfp4");
        if let (true, Some(columns)) = (packed && view.dtype() == Dtype::U8, shape.last_mut()) {
            *columns *= 2;
        }
        shape
    }

    /// A scale for each `size` numbers in a row, one byte each. NVIDIA's library wants
    /// them in tiles of 128 rows and 4 blocks, whose four parts of 32 rows are interleaved.
    fn block_scales(&self, name: &str, layer: &str, view: &TensorView, size: usize, number: impl Fn(u8) -> f32) -> Result<Blocks> {
        let &[rows, columns] = &self.unpacked_shape(name, view)[..] else { candle_core::bail!("{name} has the shape {:?}", view.shape()) };
        let scales = self.tensors.get(&format!("{layer}.weight_scale"))?;
        let (count, bytes) = (columns / size, scales.data());
        let tiles = count.div_ceil(4);
        if columns % size != 0 || bytes.len() != rows.div_ceil(128) * tiles * 512 {
            candle_core::bail!("{name} has {} scales for the shape {rows} x {columns}", bytes.len())
        }
        let at = |row: usize, block: usize| {
            let tile = row / 128 * tiles + block / 4;
            tile * 512 + row % 32 * 16 + row % 128 / 32 * 4 + block % 4
        };
        let scales = (0..rows * count).map(|i| number(bytes[at(i / count, i % count)])).collect();
        Ok(Blocks { scales, size, count })
    }

    fn scale(&self, layer: &str, note: &str) -> Result<Option<Vec<f32>>> {
        let name = format!("{layer}.{note}");
        if self.tensors.get(&name).is_err() {
            return Ok(None);
        }
        Ok(Some(self.tensors.load(&name, &Device::Cpu)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?))
    }
}

fn one_or_per_row(scale: Vec<f32>, view: &TensorView, name: &str) -> Result<Vec<f32>> {
    if scale.len() != 1 && Some(&scale.len()) != view.shape().first() {
        candle_core::bail!("{name} has {} scales for the shape {:?}", scale.len(), view.shape())
    }
    Ok(scale)
}

enum Numbers {
    F32,
    F16,
    Bf16,
    Int8,
    /// What each of the 256 bytes means.
    Fp8(Box<[f32; 256]>),
    /// Two in a byte, the first one in its upper half.
    Fp4,
}

impl Numbers {
    fn fp8() -> Self {
        Numbers::Fp8(Box::new(std::array::from_fn(|b| fp8(b as u8))))
    }
}

/// Scales for parts of a row.
struct Blocks {
    scales: Vec<f32>,
    /// Numbers for one scale, and scales in a row.
    size: usize,
    count: usize,
}

/// How the bytes of a weight become numbers.
struct Packed {
    numbers: Numbers,
    /// One, or one for each row.
    scale: Vec<f32>,
    /// The size of the turned groups (ConvRot), or 0.
    group: usize,
    blocks: Option<Blocks>,
}

impl Packed {
    fn plain(numbers: Numbers) -> Self {
        Self { numbers, scale: vec![1.0], group: 0, blocks: None }
    }

    fn scale(&self, row: usize) -> f32 {
        self.scale[if self.scale.len() == 1 { 0 } else { row }]
    }

    fn row(&self, row: usize, bytes: &[u8], out: &mut [f32]) {
        match &self.numbers {
            Numbers::F32 => out.iter_mut().zip(bytes.chunks_exact(4)).for_each(|(o, b)| *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            Numbers::F16 => out.iter_mut().zip(bytes.chunks_exact(2)).for_each(|(o, b)| *o = f16::from_le_bytes([b[0], b[1]]).to_f32()),
            Numbers::Bf16 => out.iter_mut().zip(bytes.chunks_exact(2)).for_each(|(o, b)| *o = bf16::from_le_bytes([b[0], b[1]]).to_f32()),
            Numbers::Int8 => out.iter_mut().zip(bytes).for_each(|(o, b)| *o = *b as i8 as f32),
            Numbers::Fp8(table) => out.iter_mut().zip(bytes).for_each(|(o, b)| *o = table[*b as usize]),
            Numbers::Fp4 => out.chunks_exact_mut(2).zip(bytes).for_each(|(o, b)| (o[0], o[1]) = (fp4(b >> 4), fp4(b & 15))),
        }
        if let Some(b) = &self.blocks {
            let scales = &b.scales[row * b.count..][..b.count];
            out.chunks_mut(b.size).zip(scales).for_each(|(out, s)| out.iter_mut().for_each(|o| *o *= s));
        }
        let scale = self.scale(row);
        if scale != 1.0 {
            out.iter_mut().for_each(|o| *o *= scale);
        }
        if self.group > 0 {
            // Turning twice gives the same numbers again.
            out.chunks_mut(self.group).for_each(flash::int8::turn);
        }
    }
}

/// Calls `work` with the number, the bytes and the place of every row, on all cores.
fn for_rows<T: Send>(rows: usize, bytes: &[u8], out: &mut [T], work: impl Fn(usize, &[u8], &mut [T]) + Sync) {
    let (from, to) = (bytes.len() / rows.max(1), out.len() / rows.max(1));
    if from == 0 || to == 0 {
        return;
    }
    let (share, work) = (rows.div_ceil(std::thread::available_parallelism().map_or(1, |n| n.get())), &work);
    std::thread::scope(|s| {
        for (part, (bytes, out)) in bytes.chunks(share * from).zip(out.chunks_mut(share * to)).enumerate() {
            s.spawn(move || {
                for (i, (bytes, out)) in bytes.chunks(from).zip(out.chunks_mut(to)).enumerate() {
                    work(part * share + i, bytes, out);
                }
            });
        }
    });
}

fn expand(bytes: &[u8], shape: &[usize], how: &Packed) -> Result<Tensor> {
    let mut out = vec![0f32; shape.iter().product()];
    for_rows(shape.first().copied().unwrap_or(1), bytes, &mut out, |i, bytes, out| how.row(i, bytes, out));
    Tensor::from_vec(out, shape, &Device::Cpu)
}

/// Numbers in a block of Q8, which starts with their scale as an f16.
const BLOCK: usize = 32;

fn squeeze(bytes: &[u8], shape: &[usize], how: &Packed) -> Result<QTensor> {
    let &[rows, columns] = shape else { candle_core::bail!("a weight of the shape {shape:?} cannot be compressed") };
    if columns % BLOCK != 0 {
        candle_core::bail!("rows of {columns} cannot be compressed")
    }
    let mut out = vec![0u8; rows * columns / BLOCK * (BLOCK + 2)];
    for_rows(rows, bytes, &mut out, |i, bytes, out| {
        let scale = how.scale(i);
        let blocks = out.chunks_exact_mut(BLOCK + 2);
        // Q8 already, as long as an f16 can hold the scale well.
        if matches!(how.numbers, Numbers::Int8) && how.group == 0 && scale >= f16::MIN_POSITIVE.to_f32() {
            let scale = f16::from_f32(scale).to_le_bytes();
            for (block, bytes) in blocks.zip(bytes.chunks_exact(BLOCK)) {
                block[..2].copy_from_slice(&scale);
                block[2..].copy_from_slice(bytes);
            }
            return;
        }
        let mut numbers = vec![0f32; columns];
        how.row(i, bytes, &mut numbers);
        for (block, x) in blocks.zip(numbers.chunks_exact(BLOCK)) {
            // The same as candle's own, which uses a single core.
            let scale = x.iter().fold(0f32, |a, x| a.max(x.abs())) / 127.0;
            let over = if scale != 0.0 { 1.0 / scale } else { 0.0 };
            block[..2].copy_from_slice(&f16::from_f32(scale).to_le_bytes());
            for (b, x) in block[2..].iter_mut().zip(x) {
                *b = (x * over).round() as i8 as u8;
            }
        }
    });
    let storage = QStorage::from_data(out.into(), &Device::Cpu, GgmlDType::Q8_0)?;
    QTensor::new(storage, (rows, columns))
}

/// 8 bits: sign, 4 of exponent, 3 of fraction, without infinities.
fn fp8(b: u8) -> f32 {
    let (exponent, fraction) = ((b >> 3 & 15) as i32, (b & 7) as f32);
    let size = match (exponent, b & 7) {
        (15, 7) => f32::NAN,
        (0, _) => fraction / 8.0 * 2f32.powi(-6),
        _ => (1.0 + fraction / 8.0) * 2f32.powi(exponent - 7),
    };
    if b > 127 { -size } else { size }
}

/// 4 bits: sign, 2 of exponent, 1 of fraction.
fn fp4(b: u8) -> f32 {
    let size = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][b as usize & 7];
    if b > 7 { -size } else { size }
}

fn is_power_of_four(n: usize) -> bool {
    n >= 4 && n.is_power_of_two() && n.trailing_zeros().is_multiple_of(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_hands_read_the_same() {
        let path = std::env::temp_dir().join(format!("artmancer-hands-{}.safetensors", std::process::id()));
        let tensor = |n: usize, by: usize| Tensor::from_vec((0..n).map(|i| (i * by % 251) as u8).collect::<Vec<_>>(), n, &Device::Cpu).unwrap();
        let (a, b) = (tensor(LARGE + 5, 7), tensor(2 * LARGE + 3, 13));
        candle_core::safetensors::save(&HashMap::from([("a", a.clone()), ("b", b.clone())]), &path).unwrap();
        let w = Weights::open(&[&path]).unwrap();
        let Source::File(f) = &w.source else { unreachable!() };
        for speed in [0.0, f64::MAX] {
            for (name, t) in [("a", &a), ("b", &b)] {
                f.speed.set(speed);
                assert!(f.bytes(name).unwrap() == t.to_vec1::<u8>().unwrap());
            }
        }
        drop(w);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_new_part_shows_after_the_first_block() {
        let weights = |names: &[&str]| Weights::from(names.iter().map(|n| (n.to_string(), Tensor::zeros(1, DType::F32, &Device::Cpu).unwrap())).collect::<HashMap<_, _>>());
        let known = ["first.weight", "blocks.0.a.weight", "blocks.0.b.0.weight", "blocks.11.a.weight", "blocks.11.b.0.weight"];
        for (more, fine) in [(None, true), (Some("blocks.11.c.weight"), false), (Some("second.weight"), false)] {
            let mut w = weights(&known.into_iter().chain(more).collect::<Vec<_>>());
            w.take("first.weight", DType::F32).unwrap();
            assert_eq!(w.nothing_new(&["blocks."]).is_ok(), more != Some("second.weight"));
            w.take("blocks.0.a.weight", DType::F32).unwrap();
            w.take("blocks.0.b.0.weight", DType::F32).unwrap();
            let checked = w.nothing_new(&[]);
            assert_eq!(checked.is_ok(), fine);
            assert!(more.is_none_or(|m| checked.unwrap_err().to_string().contains(m)));
        }
    }

    #[test]
    fn leaves_out_notes_for_comfyui() {
        let path = std::env::temp_dir().join(format!("artmancer-notes-{}.safetensors", std::process::id()));
        let note = br#"{"attention": "comfy_kitchen_int8"}"#;
        let tensor = || Tensor::from_slice(note, note.len(), &Device::Cpu).unwrap();
        for prefix in ["", "model.diffusion_model."] {
            let names = ["layers.0.comfy_attention.config", "last.down.weight", "last.up.weight", "layers.0.config"].map(|n| (format!("{prefix}{n}"), tensor()));
            candle_core::safetensors::save(&HashMap::from(names), &path).unwrap();
            let w = Weights::open(&[&path]).unwrap();
            assert_eq!(w.unused().collect::<Vec<_>>(), ["layers.0.config"]);
            drop(w);
        }
        std::fs::remove_file(path).unwrap();
    }
}
