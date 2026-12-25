// SPDX-License-Identifier: Apache-2.0
// The two norms before a prompt's attention (q_norm, kv_norm) in one launch, TF_DSV41_ATTN_RMS2_CUDA=1: the bytes of Triton's
// _rms2 (cuda/rmsnorm.py), which works in float64 throughout. The idea of a kernel for them is jayleaton's
// (deepseek-v41-tensorfold-spark patch 0131, float32, other bytes); this one is written anew.
//
// The sum of squares is taken in float64 in _rms2's order, and its rsqrt with the same instruction, so rn is _rms2's. The products
// (x rn) w are taken in float32: at most 2 roundings away from _rms2's float64 value, whose own way to bf16 goes through float32.
// The two can only end in different bf16 values if the float32 one lies within a few steps of the middle between two bf16 values:
// those (about 1 in 5,000) are taken again in float64 with _rms2's operations.
#pragma once

constexpr int RMS2_NT = 128;                      // four rows a block, a warp a row

struct Rms2Args {
    const uint16_t* xa; const float* wa; uint16_t* oa; long long xa_rs, oa_rs;
    const uint16_t* xb; const float* wb; uint16_t* ob; long long xb_rs, ob_rs;
    float inv_ka, inv_kb, eps;
    int n, ka, kb;                                // rows; widths, multiples of 128
};
static_assert(sizeof(Rms2Args) == 104, "Rms2Args ABI");

__device__ __forceinline__ double rsqrt_approx64(double v) {
    double y;
    asm("rsqrt.approx.f64 %0, %1;" : "=d"(y) : "d"(v));
    return y;
}
__device__ __forceinline__ double shfl64(double v, int off) {
    return __hiloint2double(__shfl_xor_sync(FULL, __double2hiint(v), off), __shfl_xor_sync(FULL, __double2loint(v), off));
}

__device__ __forceinline__ float rms2_out(float x, float w, float rnf, double rn) {
    const float y = __fmul_rn(__fmul_rn(x, rnf), w);
    const uint32_t low = __float_as_uint(y) & 0xffffu;
    const float m = fabsf(y);
    if (low - 0x7ff8u <= 16u || ((m < 1e-30f || !(m < 1e38f)) && x != 0.0f))
        return static_cast<float>((rn * static_cast<double>(x)) * static_cast<double>(w));
    return y;
}

template <int STEPS>                              // 128 values a step
__device__ __forceinline__ void rms2_row(const uint16_t* x, const float* w, uint16_t* o, float inv_k, float eps, int lane) {
    uint2 v[STEPS];
    double acc[4][4];                             // _rms2's 512 running sums: [its warp][its thread's four values]
#pragma unroll
    for (int i = 0; i < STEPS; ++i) v[i] = reinterpret_cast<const uint2*>(x)[32 * i + lane];
#pragma unroll
    for (int i = 0; i < STEPS; ++i) {
        const float2 p = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v[i].x));
        const float2 q = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v[i].y));
        const float s[4] = {p.x * p.x, p.y * p.y, q.x * q.x, q.y * q.y};      // exact: 8 bits squared
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[i & 3][e] = i < 4 ? static_cast<double>(s[e]) : acc[i & 3][e] + static_cast<double>(s[e]);
    }
    double t[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) t[j] = ((acc[j][0] + acc[j][1]) + acc[j][2]) + acc[j][3];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
#pragma unroll
        for (int j = 0; j < 4; ++j) t[j] = t[j] + shfl64(t[j], off);
    const double ss = (t[0] + t[2]) + (t[1] + t[3]);
    const double rn = rsqrt_approx64(ss * static_cast<double>(inv_k) + static_cast<double>(eps));
    const float rnf = static_cast<float>(rn);
#pragma unroll
    for (int i = 0; i < STEPS; ++i) {
        const float4 f = reinterpret_cast<const float4*>(w)[32 * i + lane];
        const float2 p = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v[i].x));
        const float2 q = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v[i].y));
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(rms2_out(p.x, f.x, rnf, rn), rms2_out(p.y, f.y, rnf, rn));
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(rms2_out(q.x, f.z, rnf, rn), rms2_out(q.y, f.w, rnf, rn));
        reinterpret_cast<uint2*>(o)[32 * i + lane] = make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    }
}

template <int KA, int KB>
__device__ __forceinline__ void rms2_body(const Rms2Args& a) {
    const long long r = static_cast<long long>(blockIdx.x) * (RMS2_NT / 32) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (r >= a.n) return;
    if (blockIdx.y == 0) rms2_row<KA / 128>(a.xa + r * a.xa_rs, a.wa, a.oa + r * a.oa_rs, a.inv_ka, a.eps, lane);
    else rms2_row<KB / 128>(a.xb + r * a.xb_rs, a.wb, a.ob + r * a.ob_rs, a.inv_kb, a.eps, lane);
}
