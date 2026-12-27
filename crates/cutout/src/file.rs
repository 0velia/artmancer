//! Reads a `.tflite` file. That is a FlatBuffer: tables that say where their fields are. Only
//! what a network of 32-bit numbers needs is here. Every step is checked, because the file
//! comes from elsewhere.

use candle_core::{bail, Result};

/// A table in the file: its place, and that of the list of its fields.
#[derive(Clone, Copy)]
pub struct Table<'a> {
    all: &'a [u8],
    at: usize,
    fields: usize,
}

fn bytes<const N: usize>(all: &[u8], at: usize) -> Result<[u8; N]> {
    match at.checked_add(N).and_then(|end| all.get(at..end)) {
        Some(b) => Ok(b.try_into().expect("as long as asked for")),
        None => bail!("the file ends too early"),
    }
}

fn u32_at(all: &[u8], at: usize) -> Result<usize> {
    Ok(u32::from_le_bytes(bytes(all, at)?) as usize)
}

impl<'a> Table<'a> {
    pub fn root(all: &'a [u8]) -> Result<Self> {
        if bytes::<4>(all, 4)? != *b"TFL3" {
            bail!("this is not a TensorFlow Lite model")
        }
        Self::at(all, u32_at(all, 0)?)
    }

    fn at(all: &'a [u8], at: usize) -> Result<Self> {
        let back = i32::from_le_bytes(bytes(all, at)?) as i64;
        let Ok(fields) = usize::try_from(at as i64 - back) else { bail!("a table points out of the file") };
        Ok(Self { all, at, fields })
    }

    fn field(&self, number: usize) -> Result<Option<usize>> {
        let long = u16::from_le_bytes(bytes(self.all, self.fields)?) as usize;
        let place = 4 + 2 * number;
        if place + 2 > long {
            return Ok(None);
        }
        let to = u16::from_le_bytes(bytes(self.all, self.fields + place)?) as usize;
        Ok((to > 0).then_some(self.at + to))
    }

    pub fn byte(&self, number: usize) -> Result<u8> {
        self.field(number)?.map_or(Ok(0), |at| Ok(bytes::<1>(self.all, at)?[0]))
    }

    pub fn int(&self, number: usize, usual: i32) -> Result<i32> {
        self.field(number)?.map_or(Ok(usual), |at| Ok(i32::from_le_bytes(bytes(self.all, at)?)))
    }

    fn pointed(&self, number: usize) -> Result<Option<usize>> {
        self.field(number)?.map(|at| Ok(at + u32_at(self.all, at)?)).transpose()
    }

    pub fn table(&self, number: usize) -> Result<Option<Self>> {
        self.pointed(number)?.map(|at| Self::at(self.all, at)).transpose()
    }

    /// The bytes of a list whose parts are `size` long, or none.
    pub fn list(&self, number: usize, size: usize) -> Result<&'a [u8]> {
        let Some(at) = self.pointed(number)? else { return Ok(&[]) };
        let end = u32_at(self.all, at)?.checked_mul(size).and_then(|n| n.checked_add(at + 4));
        match end.and_then(|end| self.all.get(at + 4..end)) {
            Some(b) => Ok(b),
            None => bail!("a list is longer than the file"),
        }
    }

    pub fn ints(&self, number: usize) -> Result<Vec<i32>> {
        Ok(ints(self.list(number, 4)?))
    }

    pub fn tables(&self, number: usize) -> Result<Vec<Self>> {
        let Some(start) = self.pointed(number)? else { return Ok(Vec::new()) };
        let count = self.list(number, 4)?.len() / 4;
        (0..count).map(|i| start + 4 + 4 * i).map(|at| Self::at(self.all, at + u32_at(self.all, at)?)).collect()
    }
}

pub fn ints(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

pub fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// Numbers of 16 bits.
pub fn halves(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|b| {
        let n = u16::from_le_bytes([b[0], b[1]]) as u32;
        let (sign, power, rest) = ((n >> 15) << 31, (n >> 10) & 31, n & 1023);
        let size = match power {
            0 => rest as f32 / (1 << 24) as f32,
            31 => f32::from_bits(0x7f80_0000 | rest << 13),
            _ => f32::from_bits((power + 112) << 23 | rest << 13),
        };
        f32::from_bits(size.to_bits() | sign)
    }).collect()
}

/// Weights of which only those that aren't zero are in the file. They are walked through axis by
/// axis; an axis either has all of its places, or a list of those that hold something. Behind
/// the axes of the shape come those of small blocks, if there are any.
pub fn dense(how: &Table, shape: &[usize], data: &[f32]) -> Result<Vec<f32>> {
    let whole = |v: Vec<i32>| v.into_iter().map(|n| n.max(0) as usize).collect::<Vec<_>>();
    let (order, blocks) = (whole(how.ints(0)?), whole(how.ints(1)?));
    struct Axis {
        /// Where the places of each part begin, and the places. None: it has all of them.
        some: Option<(Vec<usize>, Vec<usize>)>,
        size: usize,
        /// How much one step along it moves in the result.
        step: usize,
    }
    let list = |t: &Table, kind: usize, at: usize| -> Result<Vec<usize>> {
        let Some(l) = t.table(at)? else { bail!("a thin weight has no places") };
        Ok(match t.byte(kind)? {
            1 => ints(l.list(0, 4)?).into_iter().map(|n| n.max(0) as usize).collect(),
            2 => l.list(0, 2)?.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]]) as usize).collect(),
            3 => l.list(0, 1)?.iter().map(|b| *b as usize).collect(),
            other => bail!("places of the kind {other} are not known here"),
        })
    };
    let axes = how.tables(2)?;
    if axes.len() != order.len() || order.len() != shape.len() + blocks.len() {
        bail!("a thin weight has other axes than its shape")
    }
    let sizes = axes.iter().map(|a| Ok(a.int(1, 0)?.max(0) as usize)).collect::<Result<Vec<_>>>()?;
    let mut all = Vec::new();
    for (i, (axis, n)) in axes.iter().zip(&order).enumerate() {
        // A block's axis belongs to one of the shape, whose own steps are as long as the block.
        let block = |b: usize| order.iter().position(|o| *o == shape.len() + b).map(|at| sizes[at]);
        let (real, times) = if *n < shape.len() {
            (*n, blocks.iter().position(|b| b == n).map_or(Some(1), block))
        } else {
            (blocks.get(n - shape.len()).copied().unwrap_or(usize::MAX), Some(1))
        };
        let (Some(after), Some(times)) = (shape.get(real + 1..), times) else { bail!("a thin weight has an unknown axis") };
        let step = after.iter().product::<usize>() * times;
        let some = (axis.byte(0)? == 1).then(|| Ok::<_, candle_core::Error>((list(axis, 2, 3)?, list(axis, 4, 5)?))).transpose()?;
        let size = some.as_ref().map_or(sizes[i], |_| shape[real]);
        all.push(Axis { some, size, step });
    }
    // Every place so far: which part of the next axis it is, and where it is in the result.
    let mut now = vec![(0usize, 0usize)];
    for axis in &all {
        let mut next = Vec::new();
        for (part, at) in now {
            match &axis.some {
                None => next.extend((0..axis.size).map(|i| (part * axis.size + i, at + i * axis.step))),
                Some((begin, places)) => {
                    let (Some(a), Some(b)) = (begin.get(part), begin.get(part + 1)) else { bail!("a thin weight ends too early") };
                    let Some(here) = places.get(*a..*b) else { bail!("a thin weight has too few places") };
                    next.extend(here.iter().enumerate().map(|(i, p)| (a + i, at + p * axis.step)));
                }
            }
            if next.len() > data.len() * 64 {
                bail!("a thin weight is larger than it should be")
            }
        }
        now = next;
    }
    let mut out = vec![0.0; shape.iter().product()];
    for (from, to) in now {
        match (data.get(from), out.get_mut(to)) {
            (Some(v), Some(o)) => *o = *v,
            _ => bail!("a thin weight has places outside"),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_numbers_are_read() {
        let bytes: Vec<u8> = [0x3c00u16, 0xc000, 0x3555, 0x0000, 0x0001, 0x7bff].iter().flat_map(|n| n.to_le_bytes()).collect();
        assert_eq!(halves(&bytes), [1.0, -2.0, 0.333_251_95, 0.0, 5.960_464_5e-8, 65504.0]);
    }
}
