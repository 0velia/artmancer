//! Both ends of a fast 3 x 3 convolution (kernels/conv.h explains it), and a group
//! norm with SiLU. The first two also run without a card, slowly, for the tests.

use candle_core::{CpuStorage, CustomOp1, CustomOp2, Layout, Result, Shape, Tensor};

/// Sides of the squares that come out of one step.
pub const TILE: usize = 4;
/// Numbers for each square.
pub const PARTS: usize = 36;

/// Turns the weight's 3 x 3 numbers into `PARTS`: row and column of this, multiplied.
pub const WEIGHT: [[f32; 3]; 6] = [
    [1.0 / 4.0, 0.0, 0.0],
    [-1.0 / 6.0, -1.0 / 6.0, -1.0 / 6.0],
    [-1.0 / 6.0, 1.0 / 6.0, -1.0 / 6.0],
    [1.0 / 24.0, 1.0 / 12.0, 1.0 / 6.0],
    [1.0 / 24.0, -1.0 / 12.0, 1.0 / 6.0],
    [0.0, 0.0, 1.0],
];

/// `x` is (1, channels, height, width). Takes `count` rows of squares from `first` on,
/// and gives (`PARTS`, channels, squares).
pub fn spread(x: &Tensor, first: usize, count: usize) -> Result<Tensor> {
    x.apply_op1_no_bwd(&Spread { first, count })
}

/// `y` is (`PARTS`, channels, squares), `bias` has one number for each channel. The
/// result is (1, channels, height, width).
pub fn gather(y: &Tensor, bias: &Tensor, height: usize, width: usize) -> Result<Tensor> {
    y.apply_op2_no_bwd(bias, &Gather { height, width })
}

struct Spread {
    first: usize,
    count: usize,
}

struct Gather {
    height: usize,
    width: usize,
}

impl Spread {
    /// Channels, height, width and squares.
    fn sizes(&self, l: &Layout) -> Result<(usize, usize, usize, usize)> {
        let (one, c, h, w) = l.shape().dims4()?;
        if one != 1 || !l.is_contiguous() || self.count == 0 || self.first + self.count > h.div_ceil(TILE) {
            candle_core::bail!("rows of squares {} to {} cannot be taken from {l:?}", self.first, self.first + self.count)
        }
        Ok((c, h, w, self.count * w.div_ceil(TILE)))
    }
}

impl Gather {
    /// Channels and squares.
    fn sizes(&self, y: &Layout, bias: &Layout) -> Result<(usize, usize)> {
        let (parts, c, tiles) = y.shape().dims3()?;
        let squares = self.height.div_ceil(TILE) * self.width.div_ceil(TILE);
        if parts != PARTS || tiles != squares || bias.shape().elem_count() != c || !y.is_contiguous() || !bias.is_contiguous() {
            candle_core::bail!("{y:?} with {bias:?} does not make {} x {}", self.width, self.height)
        }
        Ok((c, tiles))
    }
}

fn spread_line(x: [f32; 6]) -> [f32; 6] {
    let [a, b, c, d, e, f] = x;
    [
        4.0 * a - 5.0 * c + e,
        -4.0 * (b + c) + d + e,
        4.0 * (b - c) - d + e,
        2.0 * (d - b) - c + e,
        2.0 * (b - d) - c + e,
        4.0 * b - 5.0 * d + f,
    ]
}

fn gather_line(y: [f32; 6]) -> [f32; 4] {
    let [a, b, c, d, e, f] = y;
    [a + b + c + d + e, b - c + 2.0 * (d - e), b + c + 4.0 * (d + e), b - c + 8.0 * (d - e) + f]
}

impl CustomOp1 for Spread {
    fn name(&self) -> &'static str {
        "spread"
    }

    fn cpu_fwd(&self, x: &CpuStorage, l: &Layout) -> Result<(CpuStorage, Shape)> {
        let (channels, h, w, tiles) = self.sizes(l)?;
        let x = &x.as_slice::<f32>()?[l.start_offset()..];
        let across = w.div_ceil(TILE);
        let mut out = vec![0f32; PARTS * channels * tiles];
        for c in 0..channels {
            for t in 0..tiles {
                // One row and column before the square, too.
                let (top, left) = (TILE * (self.first + t / across), TILE * (t % across));
                let at = |i: usize, j: usize| {
                    let (r, s) = (top + i, left + j);
                    if r > 0 && r <= h && s > 0 && s <= w { x[(c * h + r - 1) * w + s - 1] } else { 0.0 }
                };
                let down: [[f32; 6]; 6] = std::array::from_fn(|j| spread_line(std::array::from_fn(|i| at(i, j))));
                for i in 0..6 {
                    for (j, v) in spread_line(std::array::from_fn(|j| down[j][i])).into_iter().enumerate() {
                        out[((6 * i + j) * channels + c) * tiles + t] = v;
                    }
                }
            }
        }
        Ok((CpuStorage::F32(out), (PARTS, channels, tiles).into()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(&self, x: &candle_core::CudaStorage, l: &Layout) -> Result<(candle_core::CudaStorage, Shape)> {
        let (channels, h, w, tiles) = self.sizes(l)?;
        let out = cuda::spread(x, l, (channels, h, w), tiles, self.first)?;
        Ok((out, (PARTS, channels, tiles).into()))
    }
}

impl CustomOp2 for Gather {
    fn name(&self) -> &'static str {
        "gather"
    }

    fn cpu_fwd(&self, y: &CpuStorage, yl: &Layout, bias: &CpuStorage, bl: &Layout) -> Result<(CpuStorage, Shape)> {
        let (channels, tiles) = self.sizes(yl, bl)?;
        let (h, w, across) = (self.height, self.width, self.width.div_ceil(TILE));
        let (y, bias) = (&y.as_slice::<f32>()?[yl.start_offset()..], &bias.as_slice::<f32>()?[bl.start_offset()..]);
        let mut out = vec![0f32; channels * h * w];
        for c in 0..channels {
            for t in 0..tiles {
                let (top, left) = (TILE * (t / across), TILE * (t % across));
                let down: [[f32; 4]; 6] = std::array::from_fn(|j| gather_line(std::array::from_fn(|i| y[((6 * i + j) * channels + c) * tiles + t])));
                for i in 0..TILE.min(h - top) {
                    let row = gather_line(std::array::from_fn(|j| down[j][i]));
                    for j in 0..TILE.min(w - left) {
                        out[(c * h + top + i) * w + left + j] = row[j] + bias[c];
                    }
                }
            }
        }
        Ok((CpuStorage::F32(out), (1, channels, h, w).into()))
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(&self, y: &candle_core::CudaStorage, yl: &Layout, bias: &candle_core::CudaStorage, bl: &Layout) -> Result<(candle_core::CudaStorage, Shape)> {
        let (channels, tiles) = self.sizes(yl, bl)?;
        let out = cuda::gather((y, yl), (bias, bl), channels, tiles, (self.height, self.width))?;
        Ok((out, (1, channels, self.height, self.width).into()))
    }
}

/// The sum and the sum of the squares of each piece of each group of `x`, which must be
/// contiguous: (groups, pieces, 2) in f64.
#[cfg(feature = "cuda")]
pub fn sums(x: &Tensor, groups: usize) -> Result<Tensor> {
    x.apply_op1_no_bwd(&cuda::Sums { groups })
}

#[cfg(not(feature = "cuda"))]
pub fn sums(_: &Tensor, _: usize) -> Result<Tensor> {
    candle_core::bail!("this sum needs an NVIDIA card")
}

/// `silu(x * scale + shift)` for `x` (1, channels, height, width).
#[cfg(feature = "cuda")]
pub fn scaled_silu(x: &Tensor, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    x.apply_op3_no_bwd(scale, shift, &cuda::ScaledSilu)
}

#[cfg(not(feature = "cuda"))]
pub fn scaled_silu(_: &Tensor, _: &Tensor, _: &Tensor) -> Result<Tensor> {
    candle_core::bail!("this SiLU needs an NVIDIA card")
}

#[cfg(feature = "cuda")]
mod cuda {
    use std::ffi::c_void;

    use candle_core::backend::BackendStorage;
    use candle_core::cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut};
    use candle_core::{CpuStorage, CudaStorage, CustomOp1, CustomOp3, Layout, Result, Shape};

    extern "C" {
        #[allow(clippy::too_many_arguments)]
        fn artmancer_spread(x: *const f32, out: *mut f32, channels: i64, tiles: i64, height: i32, width: i32, first: i32, stream: *mut c_void) -> i32;
        #[allow(clippy::too_many_arguments)]
        fn artmancer_gather(y: *const f32, bias: *const f32, out: *mut f32, channels: i64, tiles: i64, height: i32, width: i32, stream: *mut c_void) -> i32;
        fn artmancer_piece() -> i64;
        fn artmancer_sums(x: *const f32, out: *mut f64, groups: i64, group: i64, stream: *mut c_void) -> i32;
        fn artmancer_scaled_silu(x: *const f32, scale: *const f32, shift: *const f32, out: *mut f32, channels: i64, pixels: i64, stream: *mut c_void) -> i32;
    }

    fn check(error: i32) -> Result<()> {
        if error != 0 {
            candle_core::bail!("NVIDIA's error {error}")
        }
        Ok(())
    }

    // In all of these, the caller has checked the sizes, the kernels fill the whole
    // output, and the memory stays until the stream has passed them.

    pub fn spread(x: &CudaStorage, l: &Layout, (channels, h, w): (usize, usize, usize), tiles: usize, first: usize) -> Result<CudaStorage> {
        let dev = x.device();
        let stream = dev.cuda_stream();
        let mut out = unsafe { dev.alloc::<f32>(super::PARTS * channels * tiles)? };
        {
            let x = x.as_cuda_slice::<f32>()?.slice(l.start_offset()..);
            let (x, _x) = x.device_ptr(&stream);
            let (o, _o) = out.device_ptr_mut(&stream);
            check(unsafe { artmancer_spread(x as *const f32, o as *mut f32, channels as i64, tiles as i64, h as i32, w as i32, first as i32, stream.cu_stream() as *mut c_void) })?;
        }
        Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()))
    }

    pub fn gather((y, yl): (&CudaStorage, &Layout), (bias, bl): (&CudaStorage, &Layout), channels: usize, tiles: usize, (h, w): (usize, usize)) -> Result<CudaStorage> {
        let dev = y.device();
        let stream = dev.cuda_stream();
        let mut out = unsafe { dev.alloc::<f32>(channels * h * w)? };
        {
            let y = y.as_cuda_slice::<f32>()?.slice(yl.start_offset()..);
            let bias = bias.as_cuda_slice::<f32>()?.slice(bl.start_offset()..);
            let (y, _y) = y.device_ptr(&stream);
            let (b, _b) = bias.device_ptr(&stream);
            let (o, _o) = out.device_ptr_mut(&stream);
            check(unsafe { artmancer_gather(y as *const f32, b as *const f32, o as *mut f32, channels as i64, tiles as i64, h as i32, w as i32, stream.cu_stream() as *mut c_void) })?;
        }
        Ok(CudaStorage::wrap_cuda_slice(out, dev.clone()))
    }

    pub struct Sums {
        pub groups: usize,
    }

    impl CustomOp1 for Sums {
        fn name(&self) -> &'static str {
            "sums"
        }

        fn cpu_fwd(&self, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("this sum needs an NVIDIA card")
        }

        fn cuda_fwd(&self, x: &CudaStorage, l: &Layout) -> Result<(CudaStorage, Shape)> {
            let all = l.shape().elem_count();
            if !l.is_contiguous() || self.groups == 0 || all == 0 || !all.is_multiple_of(self.groups) {
                candle_core::bail!("{l:?} does not have {} groups", self.groups)
            }
            let group = all / self.groups;
            let pieces = group.div_ceil(unsafe { artmancer_piece() } as usize);
            let dev = x.device();
            let stream = dev.cuda_stream();
            let mut out = unsafe { dev.alloc::<f64>(self.groups * pieces * 2)? };
            {
                let x = x.as_cuda_slice::<f32>()?.slice(l.start_offset()..);
                let (x, _x) = x.device_ptr(&stream);
                let (o, _o) = out.device_ptr_mut(&stream);
                check(unsafe { artmancer_sums(x as *const f32, o as *mut f64, self.groups as i64, group as i64, stream.cu_stream() as *mut c_void) })?;
            }
            Ok((CudaStorage::wrap_cuda_slice(out, dev.clone()), (self.groups, pieces, 2).into()))
        }
    }

    pub struct ScaledSilu;

    impl CustomOp3 for ScaledSilu {
        fn name(&self) -> &'static str {
            "scaled-silu"
        }

        fn cpu_fwd(&self, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout, _: &CpuStorage, _: &Layout) -> Result<(CpuStorage, Shape)> {
            candle_core::bail!("this SiLU needs an NVIDIA card")
        }

        fn cuda_fwd(&self, x: &CudaStorage, xl: &Layout, scale: &CudaStorage, al: &Layout, shift: &CudaStorage, bl: &Layout) -> Result<(CudaStorage, Shape)> {
            let (one, channels, h, w) = xl.shape().dims4()?;
            let fits = [al, bl].iter().all(|l| l.shape().elem_count() == channels && l.is_contiguous());
            if one != 1 || !xl.is_contiguous() || !fits {
                candle_core::bail!("{xl:?} cannot be scaled by {al:?} and {bl:?}")
            }
            let dev = x.device();
            let stream = dev.cuda_stream();
            let mut out = unsafe { dev.alloc::<f32>(channels * h * w)? };
            {
                let x = x.as_cuda_slice::<f32>()?.slice(xl.start_offset()..);
                let scale = scale.as_cuda_slice::<f32>()?.slice(al.start_offset()..);
                let shift = shift.as_cuda_slice::<f32>()?.slice(bl.start_offset()..);
                let (x, _x) = x.device_ptr(&stream);
                let (a, _a) = scale.device_ptr(&stream);
                let (b, _b) = shift.device_ptr(&stream);
                let (o, _o) = out.device_ptr_mut(&stream);
                check(unsafe { artmancer_scaled_silu(x as *const f32, a as *const f32, b as *const f32, o as *mut f32, channels as i64, (h * w) as i64, stream.cu_stream() as *mut c_void) })?;
            }
            Ok((CudaStorage::wrap_cuda_slice(out, dev.clone()), xl.shape().clone()))
        }
    }
}
