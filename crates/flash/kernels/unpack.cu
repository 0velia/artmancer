// Writes a weight in GGUF's Q8_0 format out as bf16, for one matrix product.
//
// Q8_0 holds blocks of 32 numbers: a scale (fp16), then 32 signed bytes.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

static constexpr int BLOCK_BYTES = 34;
static constexpr int VALUES = 8;  // for each thread, a quarter of a block

__global__ void unpack(const uint8_t *blocks, uint16_t *out, int64_t quarters) {
  const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= quarters) return;
  const uint8_t *block = blocks + i / 4 * BLOCK_BYTES;
  const float scale = __half2float(*reinterpret_cast<const __half *>(block));
  // Four pairs: the numbers start at an even address.
  const char2 *pairs = reinterpret_cast<const char2 *>(block + 2 + i % 4 * VALUES);
  ushort4 packed[2];
  uint16_t *y = reinterpret_cast<uint16_t *>(packed);
  for (int j = 0; j < VALUES / 2; j++) {
    const char2 p = pairs[j];
    y[2 * j] = __bfloat16_as_ushort(__float2bfloat16(scale * p.x));
    y[2 * j + 1] = __bfloat16_as_ushort(__float2bfloat16(scale * p.y));
  }
  ushort4 *to = reinterpret_cast<ushort4 *>(out + i * VALUES);
  to[0] = packed[0];
  to[1] = packed[1];
}

// Returns 0, or the number of NVIDIA's error.
extern "C" int artmancer_unpack(const void *blocks, void *out, int64_t values, void *stream) {
  const int64_t quarters = values / VALUES;
  const int threads = 256;
  const int64_t groups = (quarters + threads - 1) / threads;
  cudaGetLastError();
  unpack<<<(unsigned int)groups, threads, 0, static_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint8_t *>(blocks), static_cast<uint16_t *>(out), quarters);
  return cudaGetLastError();
}
