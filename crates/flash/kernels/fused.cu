// The small calculations between a model's matrices, each in one pass. In bf16 on both
// sides and f32 in between, so nothing in f32 is ever written to the card's memory.
// Each returns 0, or the number of NVIDIA's error.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

typedef __nv_bfloat16 bf16;

static constexpr int WARP = 32;
static constexpr int THREADS = 256;
static constexpr int HEAD = 128;

static unsigned int blocks(int64_t threads) { return (unsigned int)((threads + THREADS - 1) / THREADS); }

// The sum of what the threads of this block have. `sums` has room for one number from
// each warp.
__device__ __forceinline__ float total(float sum, float *sums, int warps) {
  const int warp = threadIdx.x / WARP;
#pragma unroll
  for (int far = WARP / 2; far > 0; far /= 2) sum += __shfl_xor_sync(0xffffffff, sum, far);
  if (threadIdx.x % WARP == 0) sums[warp] = sum;
  __syncthreads();
  float all = 0.f;
  for (int i = 0; i < warps; i++) all += sums[i];
  return all;
}

// Every row of `x`, less its mean if `centred`, over its root mean square, times `gain`,
// plus `shift`. One block of threads for a row.
__global__ void norm(const bf16 *x, const float *gain, const float *shift, bf16 *out, int columns, int centred, float eps) {
  __shared__ float means[THREADS / WARP];
  __shared__ float squares[THREADS / WARP];
  const int64_t row = (int64_t)blockIdx.x * columns;
  float mean = 0.f;
  if (centred) {
    for (int i = threadIdx.x; i < columns; i += THREADS) mean += __bfloat162float(x[row + i]);
    mean = total(mean, means, THREADS / WARP) / columns;
  }
  float sum = 0.f;
  for (int i = threadIdx.x; i < columns; i += THREADS) {
    const float v = __bfloat162float(x[row + i]) - mean;
    sum += v * v;
  }
  const float over = 1.f / sqrtf(total(sum, squares, THREADS / WARP) / columns + eps);
  for (int i = threadIdx.x; i < columns; i += THREADS) {
    out[row + i] = __float2bfloat16((__bfloat162float(x[row + i]) - mean) * over * gain[i] + shift[i]);
  }
}

extern "C" int artmancer_norm(const void *x, const float *gain, const float *shift, void *out, int64_t rows, int columns, int centred, float eps,
                                void *stream) {
  cudaGetLastError();
  norm<<<(unsigned int)rows, THREADS, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<const bf16 *>(x), gain, shift, static_cast<bf16 *>(out), columns, centred, eps);
  return cudaGetLastError();
}

// Each head of each token over its root mean square, times `gain`, and then turned by
// the token's angles. The numbers that turn together are neighbours (`pairs`), or stand
// half a head apart. One block of threads for a head.
__global__ void place(const bf16 *x, const float *gain, const float *cosines, const float *sines, bf16 *out, int heads, int pairs, float eps) {
  __shared__ float sums[HEAD / WARP];
  __shared__ float v[HEAD];
  const int t = threadIdx.x;
  const int64_t at = (int64_t)blockIdx.x * HEAD, token = blockIdx.x / heads;
  const float raw = __bfloat162float(x[at + t]);
  const float over = 1.f / sqrtf(total(raw * raw, sums, HEAD / WARP) / HEAD + eps);
  v[t] = raw * over * gain[t];
  __syncthreads();
  const int half = HEAD / 2;
  const int angle = pairs ? t / 2 : t % half;
  const bool second = pairs ? t % 2 : t >= half;
  const int far = pairs ? 1 : half;
  const float c = cosines[token * half + angle], s = sines[token * half + angle];
  out[at + t] = __float2bfloat16(second ? v[t] * c + v[t - far] * s : v[t] * c - v[t + far] * s);
}

extern "C" int artmancer_place(const void *x, const float *gain, const float *cosines, const float *sines, void *out, int64_t tokens, int heads,
                                 int pairs, float eps, void *stream) {
  cudaGetLastError();
  place<<<(unsigned int)(tokens * heads), HEAD, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<const bf16 *>(x), gain, cosines, sines,
                                                                                        static_cast<bf16 *>(out), heads, pairs, eps);
  return cudaGetLastError();
}

// Numbers times their gates, which share a row of `x`: MOSS-Image's own way, where the
// gates come last, or with `silu` that of Qwen Image 2.1, where they come first.
__global__ void gated(const bf16 *x, bf16 *out, int64_t rows, int columns, int silu) {
  const int64_t i = (int64_t)blockIdx.x * THREADS + threadIdx.x;
  if (i >= rows * columns) return;
  const int64_t from = i / columns * 2 * columns + i % columns;
  const float a = __bfloat162float(x[from]), b = __bfloat162float(x[from + columns]);
  out[i] = __float2bfloat16(silu ? a / (1.f + expf(-a)) * b : 4.f * tanhf(b / 4.f) / (1.f + expf(-b)) * (25.f * tanhf(a / 25.f)));
}

extern "C" int artmancer_gated(const void *x, void *out, int64_t rows, int columns, int silu, void *stream) {
  cudaGetLastError();
  gated<<<blocks(rows * columns), THREADS, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<const bf16 *>(x), static_cast<bf16 *>(out), rows, columns,
                                                                                   silu);
  return cudaGetLastError();
}

// x + y * size, with one size for each column.
__global__ void add(const bf16 *x, const bf16 *y, const bf16 *size, bf16 *out, int64_t rows, int columns) {
  const int64_t i = (int64_t)blockIdx.x * THREADS + threadIdx.x;
  if (i >= rows * columns) return;
  out[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(y[i]) * __bfloat162float(size[i % columns]));
}

extern "C" int artmancer_add(const void *x, const void *y, const void *size, void *out, int64_t rows, int columns, void *stream) {
  cudaGetLastError();
  add<<<blocks(rows * columns), THREADS, 0, static_cast<cudaStream_t>(stream)>>>(static_cast<const bf16 *>(x), static_cast<const bf16 *>(y),
                                                                                 static_cast<const bf16 *>(size), static_cast<bf16 *>(out), rows, columns);
  return cudaGetLastError();
}
