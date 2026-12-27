//! A small network from a `.tflite` file. Its layers are done one after the other, on the
//! processor.

use candle_core::{bail, Result};

use crate::file::{self, Table};
use crate::layers::{Array, Layer};

struct Step {
    layer: Layer,
    from: Vec<usize>,
    to: usize,
}

pub struct Net {
    /// What is in the file: weights, and nothing yet for what is worked out on the way.
    known: Vec<Option<Array>>,
    steps: Vec<Step>,
    first: usize,
    last: Vec<usize>,
}

impl Net {
    pub fn read(all: &[u8]) -> Result<Self> {
        let model = Table::root(all)?;
        let codes = model.tables(1)?.iter().map(|c| Ok(c.int(3, 0)?.max(c.byte(0)? as i32))).collect::<Result<Vec<_>>>()?;
        let buffers = model.tables(4)?;
        let [graph] = model.tables(2)?[..] else { bail!("the model has several networks") };
        let known = graph.tables(0)?.iter().map(|t| {
            let shape: Vec<usize> = t.ints(0)?.iter().map(|n| (*n).max(0) as usize).collect();
            let Some(buffer) = buffers.get(t.int(2, 0)? as usize) else { bail!("a weight is missing") };
            let data = buffer.list(0, 1)?;
            if data.is_empty() {
                return Ok(None);
            }
            let data = match t.byte(1)? {
                0 => file::floats(data),
                1 => file::halves(data),
                // Shapes and orders. All of them are small numbers.
                2 => file::ints(data).iter().map(|n| *n as f32).collect(),
                other => bail!("weights of the kind {other} are not known here"),
            };
            let data = match t.table(6)? {
                Some(thin) => file::dense(&thin, &shape, &data)?,
                None => data,
            };
            Array::new(shape, data).map(Some)
        }).collect::<Result<Vec<_>>>()?;
        let place = |n: i32| match usize::try_from(n) {
            Ok(n) if n < known.len() => Ok(n),
            _ => bail!("a layer takes something that isn't there"),
        };
        let steps = graph.tables(3)?.iter().map(|o| {
            let Some(code) = codes.get(o.int(0, 0)? as usize) else { bail!("a layer has no name") };
            let [to] = o.ints(2)?[..] else { bail!("a layer has several results") };
            // -1 stands for something that is left out.
            let from = o.ints(1)?.into_iter().filter(|n| *n >= 0).map(place).collect::<Result<_>>()?;
            Ok(Step { layer: Layer::read(*code, o.table(4)?)?, from, to: place(to)? })
        }).collect::<Result<Vec<_>>>()?;
        let [first] = graph.ints(1)?[..] else { bail!("the model has several inputs") };
        let first = place(first)?;
        let last = graph.ints(2)?.into_iter().map(place).collect::<Result<_>>()?;
        Ok(Self { known, steps, first, last })
    }

    /// All results for this picture, in the order of the file.
    pub fn run(&self, picture: Array) -> Result<Vec<Array>> {
        let mut made: Vec<Option<Array>> = self.known.iter().map(|_| None).collect();
        made[self.first] = Some(picture);
        // The last step that needs each one, so that it can go after that.
        let mut needed = vec![0; made.len()];
        self.steps.iter().enumerate().for_each(|(i, s)| s.from.iter().for_each(|f| needed[*f] = i));
        self.last.iter().for_each(|l| needed[*l] = usize::MAX);
        for (i, step) in self.steps.iter().enumerate() {
            let from = step.from.iter().map(|f| match made[*f].as_ref().or(self.known[*f].as_ref()) {
                Some(a) => Ok(a),
                None => bail!("a layer comes before what it needs"),
            }).collect::<Result<Vec<_>>>()?;
            let new = step.layer.run(&from)?;
            for f in step.from.iter().filter(|f| needed[**f] == i) {
                made[*f] = None;
            }
            made[step.to] = Some(new);
        }
        self.last.iter().map(|l| made[*l].take().ok_or_else(|| candle_core::Error::msg("the model has no result"))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `NET=a.tflite NET_IN=in.bin NET_OUT=out.bin cargo test -p cutout runs_one -- --ignored`
    /// writes the results one after the other, to compare them with those of Google's runner.
    #[test]
    #[ignore = "needs a model"]
    fn runs_one() {
        let get = |name: &str| std::env::var(name).expect("NET, NET_IN and NET_OUT");
        let picture = file::floats(&std::fs::read(get("NET_IN")).unwrap());
        // The one for expressions takes points, and the others a picture.
        let side = (picture.len() / 3).isqrt();
        let shape = if picture.len() == 292 { vec![1, 146, 2] } else { vec![1, side, side, 3] };
        let net = Net::read(&std::fs::read(get("NET")).unwrap()).unwrap();
        let all = net.run(Array::new(shape, picture).unwrap()).unwrap();
        let bytes: Vec<u8> = all.iter().flat_map(|a| &a.data).flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(get("NET_OUT"), bytes).unwrap();
    }
}
