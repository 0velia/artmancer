// A matrix product in signed bytes, for weights that come as bytes with one scale
// for each row. The other side is brought into the same form here, row by row, and
// first turned if the weight was turned (ConvRot). int8_gemm.h does the product.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

#include "int8_gemm.h"

static constexpr int GROUP = 256;
static constexpr int SIDE = 16;  // threads for a group, and numbers for a thread
static constexpr int MOST_THREADS = 1024;

// Times the matrix [1 1 1 -1; 1 1 -1 1; 1 -1 1 1; -1 1 1 1] / 2.
__device__ __forceinline__ void turn4(float &a, float &b, float &c, float &d) {
  const float half = 0.5f * (a + b + c + d);
  const float na = half - d, nb = half - c, nc = half - b, nd = half - a;
  a = na, b = nb, c = nc, d = nd;
}

// The same for 16 numbers, whose matrix is the Kronecker product of two of these.
__device__ __forceinline__ void turn16(float (&v)[SIDE]) {
#pragma unroll
  for (int i = 0; i < 4; i++) turn4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
#pragma unroll
  for (int i = 0; i < 4; i++) turn4(v[i], v[i + 4], v[i + 8], v[i + 12]);
}

// One row for each block of threads, 16 numbers for each thread. A group of 256 is
// turned like a square of 16 x 16: along its rows, then along its columns.
template <bool TURNED>
__global__ __launch_bounds__(MOST_THREADS) void to_bytes(const ushort4 *x, int8_t *out, float *scales, int columns) {
  extern __shared__ float square[];
  __shared__ int peak;
  const int t = threadIdx.x % SIDE, group = threadIdx.x / SIDE * GROUP;
  const int64_t row = (int64_t)blockIdx.x * columns;
  if (threadIdx.x == 0) peak = 0;

  float v[SIDE];
  const ushort4 *from = x + (row + group + t * SIDE) / 4;
#pragma unroll
  for (int i = 0; i < SIDE / 4; i++) {
    const ushort4 four = from[i];
    v[4 * i] = __bfloat162float(__ushort_as_bfloat16(four.x));
    v[4 * i + 1] = __bfloat162float(__ushort_as_bfloat16(four.y));
    v[4 * i + 2] = __bfloat162float(__ushort_as_bfloat16(four.z));
    v[4 * i + 3] = __bfloat162float(__ushort_as_bfloat16(four.w));
  }
  if (TURNED) {
    turn16(v);
#pragma unroll
    for (int i = 0; i < SIDE; i++) square[group + t * SIDE + i] = v[i];
  }
  __syncthreads();
  if (TURNED) {
#pragma unroll
    for (int i = 0; i < SIDE; i++) v[i] = square[group + i * SIDE + t];
    turn16(v);
  }

  float most = 0;
#pragma unroll
  for (int i = 0; i < SIDE; i++) most = fmaxf(most, fabsf(v[i]));
  // The threads of a group are always there, those of a whole warp are not.
#pragma unroll
  for (int far = SIDE / 2; far > 0; far /= 2) most = fmaxf(most, __shfl_xor_sync(0xffffffff, most, far));
  // Positive floats are in the same order as their bits.
  if (t == 0) atomicMax(&peak, __float_as_int(most));
  __syncthreads();
  const float scale = fmaxf(__int_as_float(peak) / 127.0f, 1e-30f);
  if (threadIdx.x == 0) scales[blockIdx.x] = scale;

  const float over = 1.0f / scale;
  int8_t *to = out + row + group;
#pragma unroll
  for (int i = 0; i < SIDE; i++) {
    const float y = fminf(127.0f, fmaxf(-127.0f, rintf(v[i] * over)));
    to[TURNED ? i * SIDE + t : t * SIDE + i] = (int8_t)(int)y;
  }
}

// `x` (rows, columns) in bf16 times the turned-over `weight` (outputs, columns), in
// bf16. `bytes` and `scales` hold `x` as bytes in between. Returns 0, NVIDIA's
// error, or -1 if the product could not start.
extern "C" int artmancer_int8(const void *x, const void *weight, const void *weight_scales, void *bytes, void *scales, void *out,
                                int rows, int columns, int outputs, int turned, void *stream) {
  const cudaStream_t s = static_cast<cudaStream_t>(stream);
  const int threads = columns / SIDE;
  if (columns % GROUP != 0 || threads > MOST_THREADS) return -1;
  cudaGetLastError();
  const auto kernel = turned ? to_bytes<true> : to_bytes<false>;
  const int shared = turned ? columns * sizeof(float) : 0;
  // More than 48 KB, for rows of over 12000 numbers, has to be asked for.
  if (const int error = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared)) return error;
  kernel<<<rows, threads, shared, s>>>(
      static_cast<const ushort4 *>(x), static_cast<int8_t *>(bytes), static_cast<float *>(scales), columns);
  if (const int error = cudaGetLastError()) return error;
  const bool started = launch_int8(static_cast<const int8_t *>(bytes), static_cast<const int8_t *>(weight), static_cast<const float *>(scales),
                                   static_cast<const float *>(weight_scales), static_cast<cutlass::bfloat16_t *>(out), rows, outputs, columns, s);
  const int error = cudaGetLastError();
  return error ? error : started ? 0 : -1;
}
