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
