//! The small calculations between a model's matrices, each in one pass. Everything in
//! bf16 must be contiguous.

use candle_core::{Result, Tensor};

/// Every row of `x`, less its mean if `centred`, over its root mean square, times a gain
/// and plus a shift for each column: `both` is (2, columns) in f32.
#[cfg(feature = "cuda")]
pub fn norm(x: &Tensor, both: &Tensor, centred: bool, eps: f32) -> Result<Tensor> {
    x.apply_op2_no_bwd(both, &cuda::Norm { centred, eps })
}

/// Normalises each head of `x` (1, tokens, heads, 128), times `gain` (128), and turns it
/// by the angles: `both` is (2, tokens, 64), cosines and sines in f32. Numbers that turn
/// together are neighbours with `pairs`, and half a head apart without.
#[cfg(feature = "cuda")]
pub fn place(x: &Tensor, gain: &Tensor, both: &Tensor, pairs: bool, eps: f32) -> Result<Tensor> {
    x.apply_op3_no_bwd(gain, both, &cuda::Place { pairs, eps })
}

/// Numbers times their gates, which share a row: MOSS-Image's own way, where the gates
/// come last, or with `silu` that of Qwen Image 2.1, where they come first.
#[cfg(feature = "cuda")]
pub fn gated(x: &Tensor, silu: bool) -> Result<Tensor> {
    x.apply_op1_no_bwd(&cuda::Gated { silu })
}

/// `x + y * size`, with one size for each column.
#[cfg(feature = "cuda")]
pub fn add(x: &Tensor, y: &Tensor, size: &Tensor) -> Result<Tensor> {
    x.apply_op3_no_bwd(y, size, &cuda::Add)
}

#[cfg(not(feature = "cuda"))]
pub use none::{add, gated, norm, place};

#[cfg(not(feature = "cuda"))]
mod none {
    use super::*;

    fn none() -> Result<Tensor> {
        candle_core::bail!("this needs an NVIDIA card")
    }

    pub fn norm(_: &Tensor, _: &Tensor, _: bool, _: f32) -> Result<Tensor> {
        none()
    }

    pub fn place(_: &Tensor, _: &Tensor, _: &Tensor, _: bool, _: f32) -> Result<Tensor> {
        none()
    }

    pub fn gated(_: &Tensor, _: bool) -> Result<Tensor> {
        none()
    }

    pub fn add(_: &Tensor, _: &Tensor, _: &Tensor) -> Result<Tensor> {
        none()
    }
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::ffi::c_void;

    use candle_core::backend::BackendStorage;
    use candle_core::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
    use candle_core::{CpuStorage, CudaStorage, CustomOp1, CustomOp2, CustomOp3, Layout, Result, Shape};
    use half::bf16;

    use crate::HEAD;

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn artmancer_norm(x: *const c_void, gain: *const f32, shift: *const f32, out: *mut c_void, rows: i64, columns: i32, centred: i32, eps: f32, stream: *mut c_void) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn artmancer_place(
            x: *const c_void,
            gain: *const f32,
            cosines: *const f32,
            sines: *const f32,
            out: *mut c_void,
            tokens: i64,
            heads: i32,
            pairs: i32,
            eps: f32,
            stream: *mut c_void,
        ) -> i32;
        fn artmancer_gated(x: *const c_void, out: *mut c_void, rows: i64, columns: i32, silu: i32, stream: *mut c_void) -> i32;
        fn artmancer_add(x: *const c_void, y: *const c_void, size: *const c_void, out: *mut c_void, rows: i64, columns: i32, stream: *mut c_void) -> i32;
    }

    fn check(error: i32) -> Result<()> {
        if error != 0 {
            candle_core::bail!("NVIDIA's error {error}")
        }
        Ok(())
    }

    /// Rows and columns, when there is something in `l` and nothing between.
    fn table(l: &Layout) -> Result<(usize, usize)> {
        let all = l.shape().elem_count();
        match l.dims().last() {
            Some(&columns) if all > 0 && l.is_contiguous() => Ok((all / columns, columns)),
            _ => candle_core::bail!("{l:?} is not a plain table"),
        }
    }

    // In all of these, the kernels fill the whole output, the sizes are checked before,
    // and the memory stays until the stream has passed them.

    pub struct Norm {
        pub centred: bool,
        pub eps: f32,
    }

    impl CustomOp2 for Norm {
        fn name(&self) -> &'static str {
            "norm"
        }

        fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("this needs an NVIDIA card")
        }

        fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout, both: &CudaStorage, bl: &Layout) -> Result<(CudaStorage, Shape)> {
            let (rows, columns) = table(xl)?;
            if table(bl)? != (2, columns) {
                candle_core::bail!("{xl:?} cannot be scaled by {bl:?}")
            }
            let dev = x.device();
            let stream = dev.cuda_stream();
            let mut out = unsafe { dev.alloc::<bf16>(rows * columns)? };
            {
                let x = x.as_cuda_slice::<bf16>()?.slice(xl.start_offset()..);
                let gain = both.as_cuda_slice::<f32>()?.slice(bl.start_offset()..);
                let shift = both.as_cuda_slice::<f32>()?.slice(bl.start_offset() + columns..);
                let (x, _x) = x.device_ptr(&stream);
                let (g, _g) = gain.device_ptr(&stream);
                let (s, _s) = shift.device_ptr(&stream);
                let (o, _o) = out.device_ptr_mut(&stream);
                check(unsafe {
                    artmancer_norm(x as *const c_void, g as *const f32, s as *const f32, o as *mut c_void, rows as i64, columns as i32, self.centred as i32, self.eps, stream.cu_stream() as *mut c_void)
                })?;
            }
            Ok((CudaStorage::wrap_cuda_slice(out, dev.clone()), xl.shape().clone()))
        }
    }

    pub struct Place {
        pub pairs: bool,
        pub eps: f32,
    }

    impl CustomOp3 for Place {
        fn name(&self) -> &'static str {
            "place"
        }

        fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("this needs an NVIDIA card")
        }

        fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout, gain: &CudaStorage, gl: &Layout, both: &CudaStorage, bl: &Layout) -> Result<(CudaStorage, Shape)> {
            let (batch, tokens, heads, head) = xl.shape().dims4()?;
            table(xl)?;
            if batch != 1 || head != HEAD || table(gl)? != (1, HEAD) || table(bl)? != (2 * tokens, HEAD / 2) {
                candle_core::bail!("{xl:?} cannot be placed with {gl:?} and {bl:?}")
            }
            let dev = x.device();
            let stream = dev.cuda_stream();
            let mut out = unsafe { dev.alloc::<bf16>(tokens * heads * HEAD)? };
            {
                let x = x.as_cuda_slice::<bf16>()?.slice(xl.start_offset()..);
                let gain = gain.as_cuda_slice::<f32>()?.slice(gl.start_offset()..);
                let cosines = both.as_cuda_slice::<f32>()?.slice(bl.start_offset()..);
                let sines = both.as_cuda_slice::<f32>()?.slice(bl.start_offset() + tokens * HEAD / 2..);
                let (x, _x) = x.device_ptr(&stream);
                let (g, _g) = gain.device_ptr(&stream);
                let (c, _c) = cosines.device_ptr(&stream);
                let (s, _s) = sines.device_ptr(&stream);
                let (o, _o) = out.device_ptr_mut(&stream);
                check(unsafe {
                    artmancer_place(
                        x as *const c_void,
                        g as *const f32,
                        c as *const f32,
                        s as *const f32,
                        o as *mut c_void,
                        tokens as i64,
                        heads as i32,
                        self.pairs as i32,
                        self.eps,
                        stream.cu_stream() as *mut c_void,
                    )
                })?;
            }
            Ok((CudaStorage::wrap_cuda_slice(out, dev.clone()), xl.shape().clone()))
        }
    }

    pub struct Gated {
        pub silu: bool,
    }

    impl CustomOp1 for Gated {
        fn name(&self) -> &'static str {
            "gated"
        }

        fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("this needs an NVIDIA card")
        }

        fn cuda_fwd(&self, x: &CudaStorage, l: &Layout) -> Result<(CudaStorage, Shape)> {
            let (rows, both) = table(l)?;
            if !both.is_multiple_of(2) {
                candle_core::bail!("{l:?} has no gate for each number")
            }
            let columns = both / 2;
            let mut dims = l.dims().to_vec();
            *dims.last_mut().expect("checked above") = columns;
            let dev = x.device();
            let stream = dev.cuda_stream();
            let mut out = unsafe { dev.alloc::<bf16>(rows * columns)? };
            {
                let x = x.as_cuda_slice::<bf16>()?.slice(l.start_offset()..);
                let (x, _x) = x.device_ptr(&stream);
                let (o, _o) = out.device_ptr_mut(&stream);
                check(unsafe { artmancer_gated(x as *const c_void, o as *mut c_void, rows as i64, columns as i32, self.silu as i32, stream.cu_stream() as *mut c_void) })?;
            }
            Ok((CudaStorage::wrap_cuda_slice(out, dev.clone()), dims.into()))
        }
    }

    pub struct Add;

    impl CustomOp3 for Add {
        fn name(&self) -> &'static str {
            "add"
        }

        fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("this needs an NVIDIA card")
        }

        fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout, y: &CudaStorage, yl: &Layout, size: &CudaStorage, sl: &Layout) -> Result<(CudaStorage, Shape)> {
            let (rows, columns) = table(xl)?;
            if table(yl)? != (rows, columns) || table(sl)? != (1, columns) {
                candle_core::bail!("{yl:?} times {sl:?} cannot be added to {xl:?}")
            }
            let dev = x.device();
            let stream = dev.cuda_stream();
            let mut out = unsafe { dev.alloc::<bf16>(rows * columns)? };
            {
                let x = x.as_cuda_slice::<bf16>()?.slice(xl.start_offset()..);
                let y = y.as_cuda_slice::<bf16>()?.slice(yl.start_offset()..);
                let size = size.as_cuda_slice::<bf16>()?.slice(sl.start_offset()..);
                let (x, _x) = x.device_ptr(&stream);
                let (y, _y) = y.device_ptr(&stream);
                let (s, _s) = size.device_ptr(&stream);
                let (o, _o) = out.device_ptr_mut(&stream);
                check(unsafe { artmancer_add(x as *const c_void, y as *const c_void, s as *const c_void, o as *mut c_void, rows as i64, columns as i32, stream.cu_stream() as *mut c_void) })?;
            }
            Ok((CudaStorage::wrap_cuda_slice(out, dev.clone()), xl.shape().clone()))
        }
    }
}
