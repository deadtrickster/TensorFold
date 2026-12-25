// Fused SwiGLU + suh + FWHT-128 + E4M3 quantization for shared-expert w2.

// Matches dsv41_pointwise::swiglu_kernel (built with --fmad=false) via explicit IEEE-RN intrinsics and NaN clamps.
// From jayleaton/deepseek-v41-tensorfold-spark (Copyright 2026 Jay Leaton, Apache-2.0, patch 0133); changed here: fp32 inputs only.
#pragma once
#include "pfdense_fp8.cuh"
#include "common/act.cuh"

namespace dsv41_pfd {

__device__ __forceinline__ float swiglu_clamp_max(float v, float hi) { return isnan(v) ? v : fminf(v, hi); }

__device__ __forceinline__ float swiglu_clamp(float v, float lo, float hi) {
    return isnan(v) ? v : fminf(fmaxf(v, lo), hi);
}

__device__ __forceinline__ float swiglu_elem(float g, float u, float lim) {
    return __fmul_rn(tf_common::silu_rn(swiglu_clamp_max(g, lim)), swiglu_clamp(u, -lim, lim));
}

// g, u [M, K] contiguous fp32 -> act = silu(clamp_max(g, limit)) * clamp(u, -limit, limit) -> x8 e4m3 + xsc [M].
__device__ __forceinline__ void swiglu_rot_quant_body(const float* __restrict__ g, const float* __restrict__ u,
                                                      const half* __restrict__ suh, uint8_t* __restrict__ x8,
                                                      float* __restrict__ xsc, int M, int K, float limit) {
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ float red[fp8::ROT_THREADS / 32];
    half* xh = reinterpret_cast<half*>(smem);
    const int row = blockIdx.x;
    if (row >= M) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    constexpr int NWR = fp8::ROT_THREADS / 32;
    float amax = 0.f;
    for (int blk = warp; blk < (K >> 7); blk += NWR) {
        const int col = blk * 128 + 4 * lane;
        const size_t xi = (size_t)row * K + col;
        float gf[4], uf[4];
        const uint4 gu = tf_common::ld_nc(reinterpret_cast<const uint4*>(g + xi));
        const uint4 uu = tf_common::ld_nc(reinterpret_cast<const uint4*>(u + xi));
        gf[0] = __uint_as_float(gu.x); gf[1] = __uint_as_float(gu.y);
        gf[2] = __uint_as_float(gu.z); gf[3] = __uint_as_float(gu.w);
        uf[0] = __uint_as_float(uu.x); uf[1] = __uint_as_float(uu.y);
        uf[2] = __uint_as_float(uu.z); uf[3] = __uint_as_float(uu.w);
        float v[4] = {
            swiglu_elem(gf[0], uf[0], limit),
            swiglu_elem(gf[1], uf[1], limit),
            swiglu_elem(gf[2], uf[2], limit),
            swiglu_elem(gf[3], uf[3], limit),
        };
        rot_quant_block(v, suh, col, xh, lane, amax);
    }
    rot_quant_finish(xh, red, amax, x8, xsc, row, K, warp, lane);
}

}  // namespace dsv41_pfd
