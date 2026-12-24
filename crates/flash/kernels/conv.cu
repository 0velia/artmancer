// What the autoencoders do most, for NVIDIA cards: both ends of a fast 3 x 3
// convolution (conv.h), and a group norm followed by SiLU. All numbers are f32.

#include <cuda_runtime.h>
#include <cstdint>

#include "conv.h"

static constexpr int THREADS = 256;

__global__ void spread(const float *x, float *out, int64_t channels, int64_t tiles, int height, int width, int first) {
  const int64_t i = (int64_t)blockIdx.x * THREADS + threadIdx.x;
  if (i < channels * tiles) spread_tile(x, out, i / tiles, i % tiles, channels, tiles, height, width, first);
}

__global__ void gather(const float *y, const float *bias, float *out, int64_t channels, int64_t tiles, int height, int width) {
  const int64_t i = (int64_t)blockIdx.x * THREADS + threadIdx.x;
  if (i < channels * tiles) gather_tile(y, bias, out, i / tiles, i % tiles, channels, tiles, height, width);
}

// A piece of a group, one for each block of threads.
static constexpr int64_t PIECE = THREADS * 64;

// The sum, and the sum of the squares, of each piece of each group.
__global__ void sums(const float *x, double *out, int64_t group, int64_t pieces) {
  __shared__ double shared[2][THREADS];
  const int64_t block = blockIdx.x;
  const float *from = x + block / pieces * group;
  const int64_t start = block % pieces * PIECE;
  float sum = 0, squares = 0;
  for (int64_t i = start + threadIdx.x; i < start + PIECE && i < group; i += THREADS) {
    sum += from[i];
    squares += from[i] * from[i];
  }
  shared[0][threadIdx.x] = sum;
  shared[1][threadIdx.x] = squares;
  for (int half = THREADS / 2; half > 0; half /= 2) {
    __syncthreads();
    if (threadIdx.x < half) {
      shared[0][threadIdx.x] += shared[0][threadIdx.x + half];
      shared[1][threadIdx.x] += shared[1][threadIdx.x + half];
    }
  }
  if (threadIdx.x == 0) {
    out[2 * block] = shared[0][0];
    out[2 * block + 1] = shared[1][0];
  }
}

// silu(x * scale + shift), with a scale and a shift for each channel.
__global__ void scaled_silu(const float *x, const float *scale, const float *shift, float *out, int64_t channels, int64_t pixels) {
  const int64_t i = (int64_t)blockIdx.x * THREADS + threadIdx.x;
  if (i >= channels * pixels) return;
  const int64_t c = i / pixels;
  const float y = x[i] * scale[c] + shift[c];
  out[i] = y / (1.f + expf(-y));
}

static unsigned int blocks(int64_t threads) { return (unsigned int)((threads + THREADS - 1) / THREADS); }

// Each returns 0, or the number of NVIDIA's error.
extern "C" int artmancer_spread(const float *x, float *out, int64_t channels, int64_t tiles, int height, int width, int first, void *stream) {
  cudaGetLastError();
  spread<<<blocks(channels * tiles), THREADS, 0, static_cast<cudaStream_t>(stream)>>>(x, out, channels, tiles, height, width, first);
  return cudaGetLastError();
}

extern "C" int artmancer_gather(const float *y, const float *bias, float *out, int64_t channels, int64_t tiles, int height, int width, void *stream) {
  cudaGetLastError();
  gather<<<blocks(channels * tiles), THREADS, 0, static_cast<cudaStream_t>(stream)>>>(y, bias, out, channels, tiles, height, width);
  return cudaGetLastError();
}

extern "C" int64_t artmancer_piece() { return PIECE; }

extern "C" int artmancer_sums(const float *x, double *out, int64_t groups, int64_t group, void *stream) {
  const int64_t pieces = (group + PIECE - 1) / PIECE;
  cudaGetLastError();
  sums<<<(unsigned int)(groups * pieces), THREADS, 0, static_cast<cudaStream_t>(stream)>>>(x, out, group, pieces);
  return cudaGetLastError();
}

extern "C" int artmancer_scaled_silu(const float *x, const float *scale, const float *shift, float *out, int64_t channels, int64_t pixels, void *stream) {
  cudaGetLastError();
  scaled_silu<<<blocks(channels * pixels), THREADS, 0, static_cast<cudaStream_t>(stream)>>>(x, scale, shift, out, channels, pixels);
  return cudaGetLastError();
}
