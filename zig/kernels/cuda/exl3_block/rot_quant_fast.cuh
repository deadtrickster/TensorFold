// Fused register-cached paired FWHT+E4M3 quantize fast path for 256-thread CTAs (K <= 5120, bit-exact, 0 flags).
// From jayleaton/deepseek-v41-tensorfold-spark (Copyright 2026 Jay Leaton, Apache-2.0), unchanged.
#pragma once

namespace dsv41_rot {

__device__ __forceinline__ uint2 rot_step(float2 xa, float2 xb, uint2 su, int lane, float& amax, uint32_t& amh) {
    const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&su.x));
    const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&su.y));
    float v[4] = {xa.x * sa.x, xa.y * sa.y, xb.x * sb.x, xb.y * sb.y};
    tf_exl3::fwht128(v, lane);
    const half2 h0 = __floats2half2_rn(v[0] * tf_exl3::HAD_SCALE, v[1] * tf_exl3::HAD_SCALE);
    const half2 h1 = __floats2half2_rn(v[2] * tf_exl3::HAD_SCALE, v[3] * tf_exl3::HAD_SCALE);
    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&h0);
    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&h1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    (void)amax;
    const uint32_t a0 = u0 & 0x7fff7fffu, a1 = u1 & 0x7fff7fffu;
    uint32_t t;
    asm("max.f16x2 %0, %1, %2;\n" : "=r"(t) : "r"(a0), "r"(a1));
    asm("max.f16x2 %0, %0, %1;\n" : "+r"(amh) : "r"(t));
#else
    (void)amh;
    const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
#endif
    return make_uint2(u0, u1);
}

template <bool BF16, bool NC_X, int MAX_IT = 5, typename PackFn, typename StoreFn>
__device__ __forceinline__ void pair_fast(const uint16_t* xrow, const half* s0_row, const half* s1_row, uint8_t* o0,
                                          uint8_t* o1, float* sc0_out, float* sc1_out, float (&red)[2][8], int K,
                                          int warp, int lane, PackFn&& pack, StoreFn&& store) {
    constexpr int NWR = 8;
    const int KB = K >> 7;
    auto load_x = [&](int col) -> uint2 {
        if constexpr (NC_X) return tf_common::ld_nc2(xrow + col);
        else return __ldg(reinterpret_cast<const uint2*>(xrow + col));
    };
    auto load_s = [&](const half* s, int col) -> uint2 {
        if constexpr (NC_X) return __ldg(reinterpret_cast<const uint2*>(s + col));
        else return tf_common::ld_nc2(s + col);
    };
    uint2 xh0[MAX_IT], xh1[MAX_IT];
    float am0 = 0.f, am1 = 0.f;
    uint32_t amh0 = 0u, amh1 = 0u;
    uint2 xc{}, s0c{}, s1c{};
    if (warp < KB) {
        const int col0 = warp * 128 + 4 * lane;
        xc = load_x(col0);
        s0c = load_s(s0_row, col0);
        s1c = load_s(s1_row, col0);
    }
#pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        const int blk = warp + it * NWR;
        if (blk >= KB) break;
        const int nblk = blk + NWR;
        uint2 xn{}, s0n{}, s1n{};
        if (it + 1 < MAX_IT && nblk < KB) {
            const int ncol = nblk * 128 + 4 * lane;
            xn = load_x(ncol);
            s0n = load_s(s0_row, ncol);
            s1n = load_s(s1_row, ncol);
        }
        float2 xa, xb;
        if constexpr (BF16) {
            xa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xc.x));
            xb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xc.y));
        } else {
            xa = __half22float2(*reinterpret_cast<const half2*>(&xc.x));
            xb = __half22float2(*reinterpret_cast<const half2*>(&xc.y));
        }
        xh0[it] = rot_step(xa, xb, s0c, lane, am0, amh0);
        xh1[it] = rot_step(xa, xb, s1c, lane, am1, amh1);
        xc = xn;
        s0c = s0n;
        s1c = s1n;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const float2 af0 = __half22float2(*reinterpret_cast<const half2*>(&amh0));
    const float2 af1 = __half22float2(*reinterpret_cast<const half2*>(&amh1));
    am0 = fmaxf(af0.x, af0.y);
    am1 = fmaxf(af1.x, af1.y);
#endif
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        am0 = fmaxf(am0, __shfl_xor_sync(0xffffffffu, am0, off));
        am1 = fmaxf(am1, __shfl_xor_sync(0xffffffffu, am1, off));
    }
    if (lane == 0) {
        red[0][warp] = am0;
        red[1][warp] = am1;
    }
    __syncthreads();
    if (warp < 2) {
        float mv = lane < NWR ? red[warp][lane] : 0.f;
#pragma unroll
        for (int off = NWR / 2; off > 0; off >>= 1) mv = fmaxf(mv, __shfl_xor_sync(0xffffffffu, mv, off));
        if (lane == 0) {
            const float sc = fmaxf(mv, 1e-12f) / 448.f;
            red[warp][0] = 1.f / sc;
            *(warp ? sc1_out : sc0_out) = sc;
        }
    }
    __syncthreads();
    const float inv0 = red[0][0], inv1 = red[1][0];
#pragma unroll
    for (int it = 0; it < MAX_IT; ++it) {
        const int blk = warp + it * NWR;
        if (blk >= KB) break;
        const int col = blk * 128 + 4 * lane;
        const float2 f00 = __half22float2(*reinterpret_cast<const half2*>(&xh0[it].x));
        const float2 f01 = __half22float2(*reinterpret_cast<const half2*>(&xh0[it].y));
        store(reinterpret_cast<uint32_t*>(o0 + col), pack(f00.x, f00.y, f01.x, f01.y, inv0, lane));
        const float2 f10 = __half22float2(*reinterpret_cast<const half2*>(&xh1[it].x));
        const float2 f11 = __half22float2(*reinterpret_cast<const half2*>(&xh1[it].y));
        store(reinterpret_cast<uint32_t*>(o1 + col), pack(f10.x, f10.y, f11.x, f11.y, inv1, lane));
    }
}

}  // namespace dsv41_rot
