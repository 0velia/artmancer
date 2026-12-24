/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * From Comfy Kitchen (github.com/Comfy-Org/comfy-kitchen, commit 17b0307), its
 * cutlass_gemm_int8.cu. Changed for this app: only bf16 results, one scale for each row of the
 * weight, no residual, and only the tiles that are chosen for rows of a multiple of 16.
 */
#pragma once

// D[m,n] = (sum over k of A[m,k] * B[n,k]) * x_scale[m] * w_scale[n], in one pass.

#include <algorithm>
#include <cmath>
#include <cstdint>

// This needs a newer CUTLASS than flash attention does. Their inline functions must
// not take each other's place when both end up in one program.
#define cutlass cutlass_for_int8
#define cute cute_for_int8

#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/default_gemm_universal_with_visitor.h"
#include "cutlass/epilogue/threadblock/fusion/visitors.hpp"

#include "int8_common.h"

namespace {
using namespace cute;
using comfy_cutlass::device_sm_count;
using comfy_cutlass::device_l2_bytes;
int64_t band_reroute_bytes(int64_t l2) {
    return std::max<int64_t>(l2 * 3 / 4, int64_t(48) << 20);
}
// Leave room for activations when a streaming INT8 weight band would fill L2.
// Keep bands across grid aspect ratios when activations outgrow the cache.
struct ThreadblockSwizzleBandedStreamK : comfy_cutlass::ThreadblockSwizzleLeanStreamKT<32> {
    using Base = comfy_cutlass::ThreadblockSwizzleLeanStreamKT<32>;
    ThreadblockSwizzleBandedStreamK() = default;
    bool prefer_bands = false;

    template<typename... Args>
    ThreadblockSwizzleBandedStreamK(cutlass::gemm::GemmUniversalMode mode,
        cutlass::gemm::GemmCoord problem, cutlass::gemm::GemmCoord tile, Args... args)
        : Base(mode, problem, tile, args...) {
        const int64_t l2 = device_l2_bytes();
        prefer_bands = l2 >= comfy_cutlass::kBandRetainL2Bytes &&
                       int64_t(problem.m()) * problem.k() > band_reroute_bytes(l2);
        if (l2 >= comfy_cutlass::kBandRetainL2Bytes && int64_t(problem.m()) * problem.k() > l2) {
            const int cache_band = std::max(1, int(l2 / (2 * int64_t(tile.n()) * problem.k())));
            band_tiles = std::min(band_tiles, cache_band);
        }
    }

    CUTLASS_DEVICE
    cutlass::gemm::GemmCoord get_tile_offset(int tile_index) const {
        return Base::get_tile_offset(tile_index, prefer_bands);
    }
};

template <typename ThreadMap, bool Scalar>
struct WeightScaleBroadcast;

template <typename ThreadMap>
struct WeightScaleBroadcast<ThreadMap, false> {
    using Type = cutlass::epilogue::threadblock::VisitorRowBroadcast<
        ThreadMap, float, cute::Stride<_0, _1, int32_t>>;

    static typename Type::Arguments arguments(const float* scale, int n) {
        return {scale, 0.f, {_0{}, _1{}, n}};
    }
};

template <typename ThreadMap>
struct WeightScaleBroadcast<ThreadMap, true> {
    using Type = cutlass::epilogue::threadblock::VisitorScalarBroadcast<float>;

    static typename Type::Arguments arguments(const float* scale, int) {
        typename Type::Arguments result{};
        result.scalar_ptrs[0] = scale;
        return result;
    }
};

// One fused int8 GEMM, parameterized on output type AND tile/warp/stage config.
// bias is read in ElementOutput (nullptr broadcasts 0).
template <typename ElementOutput, int TBM, int TBN, int TBK, int WM, int WN, int WK, int NumStages,
          typename ArchTag = cutlass::arch::Sm80,
          bool ScalarWeightScale = false, int AlignmentAB = 16,
          typename ThreadblockSwizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>>
struct FusedInt8Gemm {
    using ElementA = int8_t; using ElementB = int8_t;
    using ElementC = ElementOutput;
    using ElementAcc = int32_t; using ElementCompute = float;
    using LayoutA = cutlass::layout::RowMajor;
    using LayoutB = cutlass::layout::ColumnMajor;   // B[N,K] row == [K,N] col
    using LayoutC = cutlass::layout::RowMajor;
    static constexpr int AlignA = AlignmentAB, AlignB = AlignmentAB;
    static constexpr int AlignC = 128 / cutlass::sizeof_bits<ElementC>::value;
    using TB   = cutlass::gemm::GemmShape<TBM, TBN, TBK>;
    using Warp = cutlass::gemm::GemmShape<WM, WN, WK>;
    using Inst = cutlass::gemm::GemmShape<16, 8, 32>;
    static constexpr int EVTStages = 1;

    using ThreadMap = cutlass::epilogue::threadblock::OutputTileThreadLayout<TB, Warp, ElementC, AlignC, EVTStages>;
    using Accum  = cutlass::epilogue::threadblock::VisitorAccFetch;
    using XScale = cutlass::epilogue::threadblock::VisitorColBroadcast<ThreadMap, ElementCompute, cute::Stride<_1, _0, int32_t>>;
    using WScale = typename WeightScaleBroadcast<ThreadMap, ScalarWeightScale>::Type;
    using Bias   = cutlass::epilogue::threadblock::VisitorRowBroadcast<ThreadMap, ElementOutput, cute::Stride<_0, _1, int32_t>>;
    using Mul0 = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies, ElementCompute, ElementCompute, cutlass::FloatRoundStyle::round_to_nearest>;
    using EVT0 = cutlass::epilogue::threadblock::Sm80EVT<Mul0, Accum, XScale>;
    using Mul1 = cutlass::epilogue::threadblock::VisitorCompute<cutlass::multiplies, ElementCompute, ElementCompute, cutlass::FloatRoundStyle::round_to_nearest>;
    using EVT1 = cutlass::epilogue::threadblock::Sm80EVT<Mul1, EVT0, WScale>;
    using Add2 = cutlass::epilogue::threadblock::VisitorCompute<cutlass::plus, ElementOutput, ElementCompute, cutlass::FloatRoundStyle::round_to_nearest>;
    using EVT2 = cutlass::epilogue::threadblock::Sm80EVT<Add2, EVT1, Bias>;
    using StoreD = cutlass::epilogue::threadblock::VisitorAuxStore<ThreadMap, ElementOutput, cutlass::FloatRoundStyle::round_to_nearest, cute::Stride<int64_t, _1, int64_t>>;
    using EVTD = cutlass::epilogue::threadblock::Sm80EVT<StoreD, EVT2>;

    using GemmKernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        ElementA, LayoutA, cutlass::ComplexTransform::kNone, AlignA,
        ElementB, LayoutB, cutlass::ComplexTransform::kNone, AlignB,
        ElementC, LayoutC, AlignC,
        ElementAcc, ElementCompute,
        cutlass::arch::OpClassTensorOp, ArchTag,
        TB, Warp, Inst, EVTD,
        ThreadblockSwizzle,
        NumStages, cutlass::arch::OpMultiplyAddSaturate, EVTStages>::GemmKernel;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

    static bool run_strided(const int8_t* A, const int8_t* B, const float* xs, const float* ws,
                            const ElementOutput* bias, ElementOutput* D, int M, int N, int K,
                            int output_stride, cudaStream_t stream) {
        const auto weight_scale_args = WeightScaleBroadcast<ThreadMap, ScalarWeightScale>::arguments(ws, N);
        typename EVTD::Arguments cb{
            { {  { {}, {const_cast<float*>(xs), 0.f, {_1{}, _0{}, M}}, {} },
                 weight_scale_args, {} },
              {const_cast<ElementOutput*>(bias), ElementOutput(0), {_0{}, _1{}, N}}, {} },
            {D, {output_stride, _1{}, M * output_stride}} };
        return comfy_cutlass::launch_universal<Gemm>(
            A, B, cb, M, N, K, stream);
    }
};

int select_fused_int8_config(int m, int n, int k) {
    const int64_t mn = int64_t(m) * n;
    if (n <= 24832) {
        if (mn <= 1477632) {
            if (mn <= 259072) return k <= 7296 ? 6 : 12;
            return int64_t(n) * k <= 16252928 ? 2 : 12;
        }
        if (mn <= 4193792) {
            return int64_t(n) * k <= 5275648 ? 1 : 12;
        }
        return int64_t(m) * k <= int64_t(n) * 5675 ? 0 : 13;
    }
    if (int64_t(n) * k <= int64_t(m) * 11096) return 0;
    return mn <= 108003328 ? 0 : 13;
}

// The tree ignores wave quantization: at decoder-tile M (~2k rows) its 128x256
// pick can leave a 2.1-wave grid where 128x128 wins despite ~8% lower per-tile
// throughput. Between those two, take the smaller wave-rounding x tile-cost.
int wave_guard(int m, int n, int selected) {
    if (selected != 0 && selected != 1) return selected;
    const int sms = device_sm_count();
    auto cost = [&](int64_t tile_n, double per_tile) {
        const double waves = double(((m + 127) / 128) * ((n + tile_n - 1) / tile_n)) / sms;
        return std::ceil(waves) / waves * per_tile;
    };
    return cost(256, 1.0) <= cost(128, 1.08) ? 0 : 1;
}

int choose_fused_int8_config(int m, int n, int k) {
    const int selected = wave_guard(m, n, select_fused_int8_config(m, n, k));
    if (selected != 0 && selected != 1) return selected;
    // Use cache bands once activations outgrow L2, including N-wide grids.
    // Small caches retain their existing grid-aspect policy.
    // Measured crossovers: 66-88 MB at 96 MB L2, 42-63 MB at 36 MB.
    const int64_t l2 = device_l2_bytes();
    const bool bands = l2 >= comfy_cutlass::kBandRetainL2Bytes || (m + 127) / 128 >= (n + 255) / 256;
    return (bands && int64_t(m) * k > band_reroute_bytes(l2)) ? 13 : selected;
}

template <int TBM, int TBN, int WM, int NumStages,
          typename Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>>
bool run_int8(const int8_t* A, const int8_t* B, const float* xs, const float* ws,
              cutlass::bfloat16_t* D, int M, int N, int K, cudaStream_t stream) {
    return FusedInt8Gemm<cutlass::bfloat16_t, TBM, TBN, 64, WM, 64, 64, NumStages, cutlass::arch::Sm80,
                         false, 16, Swizzle>::run_strided(A, B, xs, ws, nullptr, D, M, N, K, N, stream);
}

bool launch_int8(const int8_t* A, const int8_t* B, const float* xs, const float* ws,
                 cutlass::bfloat16_t* D, int M, int N, int K, cudaStream_t stream) {
    switch (choose_fused_int8_config(M, N, K)) {
        case 0: return run_int8<128, 256, 64, 3>(A, B, xs, ws, D, M, N, K, stream);
        case 1: return run_int8<128, 128, 64, 4>(A, B, xs, ws, D, M, N, K, stream);
        case 2: return run_int8<64, 128, 32, 4>(A, B, xs, ws, D, M, N, K, stream);
        case 6: return run_int8<16, 128, 16, 4>(A, B, xs, ws, D, M, N, K, stream);
        case 12: return run_int8<128, 128, 64, 4, ThreadblockSwizzleBandedStreamK>(A, B, xs, ws, D, M, N, K, stream);
        default: return run_int8<128, 256, 64, 3, ThreadblockSwizzleBandedStreamK>(A, B, xs, ws, D, M, N, K, stream);
    }
}

}  // namespace
