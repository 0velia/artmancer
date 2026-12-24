//! Jobs written for NVIDIA cards: attention without ever writing out the table of
//! scores, products with compressed weights, and convolutions for the autoencoders.

pub mod conv;
pub mod fused;
pub mod int8;

use candle_core::{Result, Tensor};

/// The only head size that was compiled.
pub const HEAD: usize = 128;

/// q, k and v: (batch, length, heads, 128) in bf16. k and v may have fewer heads,
/// each shared by several of q. The result has the shape of q.
#[cfg(feature = "cuda")]
pub fn attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    q.apply_op3_no_bwd(k, v, &cuda::Flash)
}

#[cfg(not(feature = "cuda"))]
pub fn attention(_: &Tensor, _: &Tensor, _: &Tensor) -> Result<Tensor> {
    candle_core::bail!("flash attention needs an NVIDIA card")
}

/// A weight in GGUF's Q8_0 format, its raw bytes in `blocks`, written out in bf16.
#[cfg(feature = "cuda")]
pub fn unpack(blocks: &Tensor, rows: usize, columns: usize) -> Result<Tensor> {
    blocks.apply_op1_no_bwd(&cuda::Unpack { rows, columns })
}

#[cfg(not(feature = "cuda"))]
pub fn unpack(_: &Tensor, _: usize, _: usize) -> Result<Tensor> {
    candle_core::bail!("unpacking on the card needs an NVIDIA card")
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::ffi::c_void;

    use candle_core::backend::BackendStorage;
    use candle_core::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
    use candle_core::{CpuStorage, CudaStorage, CustomOp1, CustomOp3, DType, Layout, Result, Shape};
    use half::bf16;

    /// As in kernels/flash.cu.
    #[repr(C)]
    struct Side {
        ptr: *mut c_void,
        batch: i64,
        row: i64,
        head: i64,
    }

    impl Side {
        fn new(ptr: u64, l: &Layout) -> Self {
            let s = l.stride();
            Self { ptr: ptr as *mut c_void, batch: s[0] as i64, row: s[1] as i64, head: s[2] as i64 }
        }
    }

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn artmancer_flash(
            q: Side,
            k: Side,
            v: Side,
            out: Side,
            lse: *mut c_void,
            batch: i32,
            heads: i32,
            kv_heads: i32,
            q_len: i32,
            k_len: i32,
            stream: *mut c_void,
        );
        fn artmancer_unpack(blocks: *const c_void, out: *mut c_void, values: i64, stream: *mut c_void) -> i32;
    }

    pub struct Unpack {
        pub rows: usize,
        pub columns: usize,
    }

    impl CustomOp1 for Unpack {
        fn name(&self) -> &'static str {
            "unpack"
        }

        fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("unpacking on the card needs an NVIDIA card")
        }

        fn cuda_fwd(&self, blocks: &CudaStorage, l: &Layout) -> Result<(CudaStorage, Shape)> {
            let values = self.rows * self.columns;
            if !values.is_multiple_of(32) || l.shape().elem_count() != values / 32 * 34 || !l.is_contiguous() || l.start_offset() != 0 {
                candle_core::bail!("{l:?} is not a compressed weight of {} x {}", self.rows, self.columns)
            }
            let dev = blocks.device();
            let stream = dev.cuda_stream();
            // Safety: the kernel fills all of it.
            let mut out = unsafe { dev.alloc::<bf16>(values)? };
            let error = {
                let (b, _b) = blocks.as_cuda_slice::<u8>()?.device_ptr(&stream);
                let (o, _o) = out.device_ptr_mut(&stream);
                // Safety: the sizes were checked above, and the memory stays until
                // the stream has passed this point.
                unsafe { artmancer_unpack(b as *const c_void, o as *mut c_void, values as i64, stream.cu_stream() as *mut c_void) }
            };
            if error != 0 {
                candle_core::bail!("unpacking a weight failed with NVIDIA's error {error}")
            }
            Ok((CudaStorage::wrap_cuda_slice(out, dev.clone()), (self.rows, self.columns).into()))
        }
    }

    pub struct Flash;

    impl CustomOp3 for Flash {
        fn name(&self) -> &'static str {
            "flash"
        }

        fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("flash attention needs an NVIDIA card")
        }

        fn cuda_fwd(&self, q: &CudaStorage, ql: &Layout, k: &CudaStorage, kl: &Layout, v: &CudaStorage, vl: &Layout) -> Result<(CudaStorage, Shape)> {
            let (batch, q_len, heads, dim) = ql.shape().dims4()?;
            let (kb, k_len, kv_heads, kdim) = kl.shape().dims4()?;
            let fits = kl.shape() == vl.shape() && kb == batch && dim == super::HEAD && kdim == dim && kv_heads > 0 && heads % kv_heads == 0;
            if !fits || [ql, kl, vl].iter().any(|l| l.stride()[3] != 1) || [q, k, v].iter().any(|s| s.dtype() != DType::BF16) {
                candle_core::bail!("flash attention cannot take q {ql:?}, k {kl:?}, v {vl:?} in {:?}", q.dtype())
            }
            let dev = q.device();
            let stream = dev.cuda_stream();
            // Safety: the kernel fills all of both.
            let mut out = unsafe { dev.alloc::<bf16>(ql.shape().elem_count())? };
            let mut lse = unsafe { dev.alloc::<f32>(batch * heads * q_len)? };
            {
                let q = q.as_cuda_slice::<bf16>()?.slice(ql.start_offset()..);
                let k = k.as_cuda_slice::<bf16>()?.slice(kl.start_offset()..);
                let v = v.as_cuda_slice::<bf16>()?.slice(vl.start_offset()..);
                let (q, _q) = q.device_ptr(&stream);
                let (k, _k) = k.device_ptr(&stream);
                let (v, _v) = v.device_ptr(&stream);
                let (o, _o) = out.device_ptr_mut(&stream);
                let (l, _l) = lse.device_ptr_mut(&stream);
                // Safety: the shapes and types were checked above, and the memory
                // stays until the stream has passed this point.
                unsafe {
                    artmancer_flash(
                        Side::new(q, ql),
                        Side::new(k, kl),
                        Side::new(v, vl),
                        Side::new(o, &Layout::contiguous(ql.shape())),
                        l as *mut c_void,
                        batch as i32,
                        heads as i32,
                        kv_heads as i32,
                        q_len as i32,
                        k_len as i32,
                        stream.cu_stream() as *mut c_void,
                    )
                }
            }
            Ok((CudaStorage::wrap_cuda_slice(out, dev.clone()), ql.shape().clone()))
        }
    }
}
