// The arithmetic of kernels/conv.cu, apart so that it can be tried without a card.
//
// Winograd's F(4x4, 3x3), as in Lavin and Gray, "Fast Algorithms for Convolutional
// Neural Networks": 6 x 6 pixels are turned into 36 numbers, for which a 3 x 3
// convolution is one matrix product each, and 4 x 4 pixels come back.
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define EVERYWHERE __host__ __device__ __forceinline__
#else
#define EVERYWHERE inline
#endif

EVERYWHERE void spread_line(const float *x, int step, float *y, int out) {
  const float a = x[0], b = x[step], c = x[2 * step], d = x[3 * step], e = x[4 * step], f = x[5 * step];
  y[0] = 4 * a - 5 * c + e;
  y[out] = -4 * (b + c) + d + e;
  y[2 * out] = 4 * (b - c) - d + e;
  y[3 * out] = 2 * (d - b) - c + e;
  y[4 * out] = 2 * (b - d) - c + e;
  y[5 * out] = 4 * b - 5 * d + f;
}

EVERYWHERE void gather_line(const float *y, int step, float *x, int out) {
  const float a = y[0], b = y[step], c = y[2 * step], d = y[3 * step], e = y[4 * step], f = y[5 * step];
  x[0] = a + b + c + d + e;
  x[out] = (b - c) + 2 * (d - e);
  x[2 * out] = (b + c) + 4 * (d + e);
  x[3 * out] = (b - c) + 8 * (d - e) + f;
}

// One tile of one channel of x (channels, height, width), with zeros around it.
// Tiles go along the rows, from tile row `first` on. The result is (36, channels, tiles).
EVERYWHERE void spread_tile(const float *x, float *out, int64_t channel, int64_t tile, int64_t channels, int64_t tiles, int height, int width, int first) {
  const int across = (width + 3) / 4;
  const int top = 4 * (int)(first + tile / across) - 1, left = 4 * (int)(tile % across) - 1;
  const float *picture = x + channel * height * width;
  float in[36], half[36], all[36];
  for (int i = 0; i < 6; i++) {
    for (int j = 0; j < 6; j++) {
      const int r = top + i, c = left + j;
      const bool inside = r >= 0 && r < height && c >= 0 && c < width;
      in[6 * i + j] = inside ? picture[(int64_t)r * width + c] : 0.f;
    }
  }
  for (int j = 0; j < 6; j++) spread_line(in + j, 6, half + j, 6);
  for (int i = 0; i < 6; i++) spread_line(half + 6 * i, 1, all + 6 * i, 1);
  for (int n = 0; n < 36; n++) out[(n * channels + channel) * tiles + tile] = all[n];
}

// The way back: `y` is (36, channels, tiles), the result (channels, height, width).
EVERYWHERE void gather_tile(const float *y, const float *bias, float *out, int64_t channel, int64_t tile, int64_t channels, int64_t tiles, int height, int width) {
  const int across = (width + 3) / 4;
  const int top = 4 * (int)(tile / across), left = 4 * (int)(tile % across);
  float *picture = out + channel * height * width;
  float in[36], half[24], all[16];
  for (int n = 0; n < 36; n++) in[n] = y[(n * channels + channel) * tiles + tile];
  for (int j = 0; j < 6; j++) gather_line(in + j, 6, half + j, 6);
  for (int i = 0; i < 4; i++) gather_line(half + 6 * i, 1, all + 4 * i, 1);
  for (int i = 0; i < 4 && top + i < height; i++) {
    for (int j = 0; j < 4 && left + j < width; j++) {
      picture[(int64_t)(top + i) * width + left + j] = all[4 * i + j] + bias[channel];
    }
  }
}
