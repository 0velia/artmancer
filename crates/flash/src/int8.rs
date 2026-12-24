//! A matrix product in signed bytes (kernels/int8.cu), the way ComfyUI does it for
//! its int8 files. It also runs without a card, slowly, for the tests.

use candle_core::{CpuStorage, CustomOp3, Layout, Result, Shape, Tensor, WithDType};
use half::bf16;

/// Numbers that are turned together (ConvRot).
pub const GROUP: usize = 256;
/// The longest row the kernel takes.
const LONGEST: usize = 16384;

/// Whether the kernel takes a weight with rows of `columns`, turned in groups of
/// `group` (0 if it is not turned).
pub fn fits(columns: usize, group: usize) -> bool {
    columns > 0 && columns.is_multiple_of(GROUP) && columns <= LONGEST && (group == 0 || group == GROUP)
}

/// `x` (rows, columns) in bf16 times the turned-over weight, whose signed bytes are in
/// `bytes` (outputs, columns), as u8, with the scale of each row in `scales`. With
/// `turned`, the weight was turned by ConvRot, and `x` still has to be.
pub fn linear(x: &Tensor, bytes: &Tensor, scales: &Tensor, turned: bool) -> Result<Tensor> {
    x.apply_op3_no_bwd(bytes, scales, &Linear { turned })
}

/// The product with a Hadamard matrix built from [1 1 1 -1; 1 1 -1 1; 1 -1 1 1;
/// -1 1 1 1] / 2, which is its own inverse. The length is a power of four.
pub fn turn(x: &mut [f32]) {
    let mut step = 1;
    while step < x.len() {
        for block in x.chunks_mut(4 * step) {
            for i in 0..step {
                let v = [block[i], block[i + step], block[i + 2 * step], block[i + 3 * step]];
                let half = (v[0] + v[1] + v[2] + v[3]) / 2.0;
                for k in 0..4 {
                    block[i + k * step] = half - v[3 - k];
                }
            }
        }
        step *= 4;
    }
}

/// Turns a row if asked, and rounds it to bytes. Gives their scale.
pub fn to_bytes(row: &mut [f32], turned: bool, bytes: &mut [i8]) -> f32 {
    if turned {
        row.chunks_mut(GROUP).for_each(turn);
    }
    let scale = (row.iter().fold(0f32, |a, x| a.max(x.abs())) / 127.0).max(1e-30);
    for (b, x) in bytes.iter_mut().zip(row) {
        *b = (*x / scale).round_ties_even() as i8;
    }
    scale
}

struct Linear {
    turned: bool,
}

impl Linear {
    /// Rows, columns and outputs.
    fn sizes(&self, x: &Layout, bytes: &Layout, scales: &Layout) -> Result<(usize, usize, usize)> {
        let ((rows, columns), (outputs, wide)) = (x.shape().dims2()?, bytes.shape().dims2()?);
        let whole = [x, bytes, scales].iter().all(|l| l.is_contiguous());
        if !whole || wide != columns || scales.shape().elem_count() != outputs || rows == 0 || outputs == 0 || !fits(columns, 0) {
            candle_core::bail!("{x:?} cannot be multiplied with the bytes {bytes:?} and {scales:?}")
        }
        Ok((rows, columns, outputs))
    }
}

/// The part of a slice that `l` is about.
fn part<'a, T: WithDType>(s: &'a CpuStorage, l: &Layout) -> Result<&'a [T]> {
    Ok(&s.as_slice::<T>()?[l.start_offset()..][..l.shape().elem_count()])
}

impl CustomOp3 for Linear {
    fn name(&self) -> &'static str {
        "int8-linear"
    }

    fn cpu_fwd(&self, x: &CpuStorage, xl: &Layout, bytes: &CpuStorage, bl: &Layout, scales: &CpuStorage, sl: &Layout) -> Result<(CpuStorage, Shape)> {
        let (rows, columns, outputs) = self.sizes(xl, bl, sl)?;
        let (x, bytes, scales) = (part::<bf16>(x, xl)?, part::<u8>(bytes, bl)?, part::<f32>(scales, sl)?);
        let mut out = Vec::with_capacity(rows * outputs);
        let mut small = vec![0i8; columns];
        for x in x.chunks_exact(columns) {
            let mut x: Vec<f32> = x.iter().map(|v| v.to_f32()).collect();
            let x_scale = to_bytes(&mut x, self.turned, &mut small);
            for (w, scale) in bytes.chunks_exact(columns).zip(scales) {
                let sum: i32 = small.iter().zip(w).map(|(a, b)| *a as i32 * (*b as i8) as i32).sum();
                out.push(bf16::from_f32(sum as f32 * x_scale * scale));
            }
        }
        Ok((CpuStorage::BF16(out), (rows, outputs).into()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        x: &candle_core::CudaStorage,
        xl: &Layout,
        bytes: &candle_core::CudaStorage,
        bl: &Layout,
        scales: &candle_core::CudaStorage,
        sl: &Layout,
    ) -> Result<(candle_core::CudaStorage, Shape)> {
        use std::ffi::c_void;

        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
        use candle_core::DType;

        extern "C" {
            #[allow(clippy::too_many_arguments)]
            fn artmancer_int8(
                x: *const c_void,
                weight: *const c_void,
                weight_scales: *const c_void,
                bytes: *mut c_void,
                scales: *mut c_void,
                out: *mut c_void,
                rows: i32,
                columns: i32,
                outputs: i32,
                turned: i32,
                stream: *mut c_void,
            ) -> i32;
        }

        let (rows, columns, outputs) = self.sizes(xl, bl, sl)?;
        if x.dtype() != DType::BF16 {
            candle_core::bail!("a product in bytes needs bf16, not {:?}", x.dtype())
        }
        let dev = x.device();
        let stream = dev.cuda_stream();
        // Safety: the kernels fill all of these.
        let (mut small, mut small_scales, mut out) = unsafe { (dev.alloc::<u8>(rows * columns)?, dev.alloc::<f32>(rows)?, dev.alloc::<bf16>(rows * outputs)?) };
        let error = {
            let x = x.as_cuda_slice::<bf16>()?.slice(xl.start_offset()..);
            let bytes = bytes.as_cuda_slice::<u8>()?.slice(bl.start_offset()..);
            let scales = scales.as_cuda_slice::<f32>()?.slice(sl.start_offset()..);
            let (x, _x) = x.device_ptr(&stream);
            let (w, _w) = bytes.device_ptr(&stream);
            let (ws, _ws) = scales.device_ptr(&stream);
            let (s, _s) = small.device_ptr_mut(&stream);
            let (ss, _ss) = small_scales.device_ptr_mut(&stream);
            let (o, _o) = out.device_ptr_mut(&stream);
            // Safety: the sizes were checked above, and the memory stays until the
            // stream has passed this point.
            unsafe {
                artmancer_int8(
                    x as *const c_void,
                    w as *const c_void,
                    ws as *const c_void,
                    s as *mut c_void,
                    ss as *mut c_void,
                    o as *mut c_void,
                    rows as i32,
                    columns as i32,
                    outputs as i32,
                    self.turned as i32,
                    stream.cu_stream() as *mut c_void,
                )
            }
        };
        if error != 0 {
            candle_core::bail!("a product in bytes failed with NVIDIA's error {error}")
        }
        Ok((candle_core::CudaStorage::wrap_cuda_slice(out, dev.clone()), (rows, outputs).into()))
    }
}
