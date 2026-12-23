// 0114a (TF_DSV41_ENGRAM_WKV_FP8): FP8 E4M3 + per-row FP32 scale acceleration for L{1,14}.engram.wkv on sm_89+ / sm_121.
// - Load-time GPU quantizer: BF16 W [N, K] -> plain row-major E4M3 W_fp8 [N, K] + FP32 scale [N].
// - Decode (R = 1..16): software-pipelined L2::evict_first 128-bit streaming GEMV/GEMM with SMEM-cached FP32 X [R, BK].
// - Prefill (R > 16): dynamic per-row FP8 X quantizer + native QMMA.16832 (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

#include "common/cp_async.cuh"
#include "common/qmm_frag.cuh"

namespace dsv41_engram_fp8 {

struct DecodeArgs {
    const __nv_bfloat16* __restrict__ x;
    const uint8_t* __restrict__ w_fp8;
    const float* __restrict__ w_scale;
    __nv_bfloat16* __restrict__ y;
    int R;
    int N;
    int K;
    long long x_rs;
    long long y_rs;
};

struct QmmaArgs {
    const uint8_t* __restrict__ x_fp8;
    const float* __restrict__ x_scale;
    const uint8_t* __restrict__ w_fp8;
    const float* __restrict__ w_scale;
    __nv_bfloat16* __restrict__ y;
    int M;
    int N;
    int K;
    long long y_rs;
};

__device__ __forceinline__ uint16_t pack_e4m3x2(float a, float b) {
#if __CUDA_ARCH__ >= 890
    return static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
#else
    (void)a;
    (void)b;
    return 0u;
#endif
}

__device__ __forceinline__ void unpack_e4m3x16(uint4 w, float (&f)[16]) {
#if __CUDA_ARCH__ >= 890
    const uint32_t words[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint16_t lo = static_cast<uint16_t>(words[i] & 0xffffu);
        const uint16_t hi = static_cast<uint16_t>(words[i] >> 16);
        uint32_t h01, h23;
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h01) : "h"(lo));
        asm("cvt.rn.f16x2.e4m3x2 %0, %1;\n" : "=r"(h23) : "h"(hi));
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&h01));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&h23));
        f[4 * i + 0] = a.x;
        f[4 * i + 1] = a.y;
        f[4 * i + 2] = b.x;
        f[4 * i + 3] = b.y;
    }
#else
    (void)w;
#pragma unroll
    for (int i = 0; i < 16; ++i) f[i] = 0.0f;
#endif
}

// Per-row BF16 -> E4M3 + FP32 scale quantizer (shared by load-time W quantization and prefill dynamic-X quantization).
__device__ __forceinline__ void quant_bf16_rows_body(const __nv_bfloat16* __restrict__ src,
                                                     long long src_rs,
                                                     uint8_t* __restrict__ dst_fp8,
                                                     float* __restrict__ dst_scale,
                                                     int rows,
                                                     int K) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const __nv_bfloat16* srow = src + static_cast<size_t>(row) * static_cast<size_t>(src_rs);
    uint8_t* drow = dst_fp8 + static_cast<size_t>(row) * static_cast<size_t>(K);
    const bool vec8 = ((reinterpret_cast<uintptr_t>(srow) & 15u) == 0u) && ((K & 7) == 0);

    float amax = 0.0f;
    if (vec8) {
        for (int col = static_cast<int>(threadIdx.x) * 8; col < K; col += 256 * 8) {
            const uint4 raw = *reinterpret_cast<const uint4*>(srow + col);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            const float m01 = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            const float m23 = fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)));
            amax = fmaxf(amax, fmaxf(m01, m23));
        }
    } else {
        for (int col = static_cast<int>(threadIdx.x); col < K; col += 256) {
            amax = fmaxf(amax, fabsf(__bfloat162float(srow[col])));
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float sm[8];
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) {
            const float sc = (m > 1e-30f) ? (m * (1.0f / 448.0f)) : 1.0f;
            sm[0] = 1.0f / sc;
            dst_scale[row] = sc;
        }
    }
    __syncthreads();
    const float inv = sm[0];

    if (vec8) {
        for (int col = static_cast<int>(threadIdx.x) * 8; col < K; col += 256 * 8) {
            const uint4 raw = *reinterpret_cast<const uint4*>(srow + col);
            const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
            const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
            const uint32_t p0 = static_cast<uint32_t>(pack_e4m3x2(f0.x * inv, f0.y * inv)) |
                                (static_cast<uint32_t>(pack_e4m3x2(f1.x * inv, f1.y * inv)) << 16);
            const uint32_t p1 = static_cast<uint32_t>(pack_e4m3x2(f2.x * inv, f2.y * inv)) |
                                (static_cast<uint32_t>(pack_e4m3x2(f3.x * inv, f3.y * inv)) << 16);
            *reinterpret_cast<uint2*>(drow + col) = make_uint2(p0, p1);
        }
    } else {
        for (int col = static_cast<int>(threadIdx.x); col < K; col += 256) {
            const float v = __bfloat162float(srow[col]) * inv;
#if __CUDA_ARCH__ >= 890
            drow[col] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
#else
            (void)v;
            drow[col] = 0u;
#endif
        }
    }
}

// Coherent L2::evict_last 128-bit load for X [R, K] activations across CTAs.
__device__ __forceinline__ uint4 ld_x_evict_last(const uint4* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
    uint4 r;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p), "l"(pol));
    return r;
#else
    return *p;
#endif
}

template <int R_MAX, bool R_EXACT, int BN_WARP, int STEPS>
__device__ __forceinline__ void decode_body(const DecodeArgs a) {
    constexpr int NWARPS = 4;
    constexpr int THREADS = NWARPS * 32;
    constexpr int BN_CTA = NWARPS * BN_WARP;
    constexpr int BK = STEPS * 512;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n0 = static_cast<int>(blockIdx.x) * BN_CTA + warp * BN_WARP;
    if (static_cast<int>(blockIdx.x) * BN_CTA >= a.N) return;

    __shared__ __align__(16) float4 sm_x[STEPS][R_MAX][4][32];

    const uint64_t w_pol = tf_common::ld_nc_evict_pol();
    const uint8_t* w_rows[BN_WARP];
    bool n_ok[BN_WARP];
#pragma unroll
    for (int b = 0; b < BN_WARP; ++b) {
        n_ok[b] = (n0 + b) < a.N;
        w_rows[b] = a.w_fp8 + static_cast<size_t>(n_ok[b] ? (n0 + b) : 0) * static_cast<size_t>(a.K);
    }

    auto load_w_step = [&](int k_step_base, uint4 (&dst)[BN_WARP]) {
        const int k_col = k_step_base + lane * 16;
        const bool k_ok = k_col < a.K;
#pragma unroll
        for (int b = 0; b < BN_WARP; ++b) {
            if (n_ok[b] && k_ok) {
                dst[b] = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(w_rows[b] + k_col), w_pol);
            } else {
                dst[b] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto stage_x_tile = [&](int k_tile_base) {
        constexpr int CHUNKS = BK / 8; // 64 (STEPS=1) or 128 (STEPS=2)
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            const bool r_ok = R_EXACT || (r < a.R);
            const __nv_bfloat16* xrow = a.x + static_cast<size_t>(r_ok ? r : 0) * static_cast<size_t>(a.x_rs);
            const bool vec_ok = ((reinterpret_cast<uintptr_t>(xrow) & 15u) == 0u);
            for (int idx = tid; idx < CHUNKS; idx += THREADS) {
                const int s = idx >> 6;
                const int rem = idx & 63;
                const int el_lane = rem >> 1;
                const int half_i = rem & 1;
                const int k_col = k_tile_base + s * 512 + el_lane * 16 + half_i * 8;
                float4 f0 = make_float4(0.f, 0.f, 0.f, 0.f);
                float4 f1 = make_float4(0.f, 0.f, 0.f, 0.f);
                if (r_ok && k_col < a.K) {
                    if (vec_ok) {
                        const uint4 raw = ld_x_evict_last(reinterpret_cast<const uint4*>(xrow + k_col));
                        const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                        const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                        const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.z));
                        const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.w));
                        f0 = make_float4(a0.x, a0.y, a1.x, a1.y);
                        f1 = make_float4(a2.x, a2.y, a3.x, a3.y);
                    } else {
                        f0 = make_float4(__bfloat162float(xrow[k_col + 0]), __bfloat162float(xrow[k_col + 1]),
                                         __bfloat162float(xrow[k_col + 2]), __bfloat162float(xrow[k_col + 3]));
                        f1 = make_float4(__bfloat162float(xrow[k_col + 4]), __bfloat162float(xrow[k_col + 5]),
                                         __bfloat162float(xrow[k_col + 6]), __bfloat162float(xrow[k_col + 7]));
                    }
                }
                sm_x[s][r][2 * half_i + 0][el_lane] = f0;
                sm_x[s][r][2 * half_i + 1][el_lane] = f1;
            }
        }
    };

    float acc[BN_WARP][R_MAX];
#pragma unroll
    for (int b = 0; b < BN_WARP; ++b)
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) acc[b][r] = 0.0f;

    const int num_tiles = (a.K + BK - 1) / BK;
    uint4 w_cur[BN_WARP];
    uint4 w_nxt[BN_WARP];

    // Prefetch first W step into registers BEFORE staging tile 0 of X into SMEM so DRAM latency hides behind SMEM fill.
    load_w_step(0, w_cur);
    stage_x_tile(0);
    __syncthreads();

    auto accumulate_step = [&](int s, const uint4 (&wv)[BN_WARP]) {
#pragma unroll
        for (int b = 0; b < BN_WARP; ++b) {
            float wf[16];
            unpack_e4m3x16(wv[b], wf);
#pragma unroll
            for (int r = 0; r < R_MAX; ++r) {
                if (R_EXACT || r < a.R) {
                    const float4 x0 = sm_x[s][r][0][lane];
                    const float4 x1 = sm_x[s][r][1][lane];
                    const float4 x2 = sm_x[s][r][2][lane];
                    const float4 x3 = sm_x[s][r][3][lane];
                    float sum = acc[b][r];
                    sum = fmaf(wf[0], x0.x, sum);
                    sum = fmaf(wf[1], x0.y, sum);
                    sum = fmaf(wf[2], x0.z, sum);
                    sum = fmaf(wf[3], x0.w, sum);
                    sum = fmaf(wf[4], x1.x, sum);
                    sum = fmaf(wf[5], x1.y, sum);
                    sum = fmaf(wf[6], x1.z, sum);
                    sum = fmaf(wf[7], x1.w, sum);
                    sum = fmaf(wf[8], x2.x, sum);
                    sum = fmaf(wf[9], x2.y, sum);
                    sum = fmaf(wf[10], x2.z, sum);
                    sum = fmaf(wf[11], x2.w, sum);
                    sum = fmaf(wf[12], x3.x, sum);
                    sum = fmaf(wf[13], x3.y, sum);
                    sum = fmaf(wf[14], x3.z, sum);
                    sum = fmaf(wf[15], x3.w, sum);
                    acc[b][r] = sum;
                }
            }
        }
    };

    for (int tile = 0; tile < num_tiles; ++tile) {
        if constexpr (STEPS == 2) {
            load_w_step(tile * BK + 512, w_nxt);
            accumulate_step(0, w_cur);
            if (tile + 1 < num_tiles) load_w_step((tile + 1) * BK, w_cur);
            accumulate_step(1, w_nxt);
        } else {
            if (tile + 1 < num_tiles) load_w_step((tile + 1) * BK, w_nxt);
            accumulate_step(0, w_cur);
            if (tile + 1 < num_tiles) {
#pragma unroll
                for (int b = 0; b < BN_WARP; ++b) w_cur[b] = w_nxt[b];
            }
        }
        if (tile + 1 < num_tiles) {
            __syncthreads();
            stage_x_tile((tile + 1) * BK);
            __syncthreads();
        }
    }

    // Warp reduction + scale * FP32 -> BF16 epilogue.
#pragma unroll
    for (int b = 0; b < BN_WARP; ++b) {
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[b][r] += __shfl_down_sync(0xffffffffu, acc[b][r], off);
            }
        }
    }

    if (lane == 0) {
        float sc[BN_WARP];
#pragma unroll
        for (int b = 0; b < BN_WARP; ++b) sc[b] = n_ok[b] ? a.w_scale[n0 + b] : 0.0f;
#pragma unroll
        for (int r = 0; r < R_MAX; ++r) {
            if (R_EXACT || r < a.R) {
                __nv_bfloat16* yrow = a.y + static_cast<size_t>(r) * static_cast<size_t>(a.y_rs) + n0;
                if constexpr (BN_WARP == 4) {
                    if (n0 + 3 < a.N && ((reinterpret_cast<uintptr_t>(yrow) & 7u) == 0u)) {
                        const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[0][r] * sc[0], acc[1][r] * sc[1]);
                        const __nv_bfloat162 p1 = __floats2bfloat162_rn(acc[2][r] * sc[2], acc[3][r] * sc[3]);
                        uint2 out2;
                        out2.x = *reinterpret_cast<const uint32_t*>(&p0);
                        out2.y = *reinterpret_cast<const uint32_t*>(&p1);
                        *reinterpret_cast<uint2*>(yrow) = out2;
                    } else {
#pragma unroll
                        for (int b = 0; b < 4; ++b)
                            if (n_ok[b]) yrow[b] = __float2bfloat16_rn(acc[b][r] * sc[b]);
                    }
                } else {
                    if (n0 + 1 < a.N && ((reinterpret_cast<uintptr_t>(yrow) & 3u) == 0u)) {
                        const __nv_bfloat162 p0 = __floats2bfloat162_rn(acc[0][r] * sc[0], acc[1][r] * sc[1]);
                        *reinterpret_cast<__nv_bfloat162*>(yrow) = p0;
                    } else {
#pragma unroll
                        for (int b = 0; b < BN_WARP; ++b)
                            if (n_ok[b]) yrow[b] = __float2bfloat16_rn(acc[b][r] * sc[b]);
                    }
                }
            }
        }
    }
}

// -- Native sm_89+ / sm_121 FP8 Tensor Core (QMMA.16832) Prefill GEMM (R > 16) ----------------------------------------

template <int KB>
__device__ __forceinline__ uint32_t swz_chunk(int r, int c) {
    static_assert(KB == 64 || KB == 128, "stage rows of 64 or 128 bytes");
    const int x = (KB == 128) ? (r & 7) : ((r >> 1) & 3);
    return static_cast<uint32_t>(r * KB + ((c ^ x) << 4));
}

template <int KB, int ROWS, int NT>
__device__ __forceinline__ void stage_fp8_rows(uint32_t dst_smem,
                                               const uint8_t* src,
                                               long long ld,
                                               int valid,
                                               int bytes,
                                               int tid) {
    constexpr int CH = KB / 16;
    const int chunks = bytes >> 4;
#pragma unroll
    for (int i = tid; i < ROWS * CH; i += NT) {
        const int r = i / CH;
        const int c = i % CH;
        const bool ok = (r < valid) && (c < chunks);
        tf_common::cp16z(dst_smem + swz_chunk<KB>(r, c), ok ? (src + static_cast<size_t>(r) * ld + c * 16) : src, ok);
    }
}

template <int KB>
__device__ __forceinline__ void ld_frag_a(uint32_t base_smem, int row0, int st, int lane, uint32_t (&a)[4]) {
    const int m = lane >> 3;
    const int r = row0 + (lane & 7) + ((m & 1) << 3);
    uint32_t addr = base_smem + swz_chunk<KB>(r, 2 * st + (m >> 1));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr));
}

template <int KB>
__device__ __forceinline__ void ld_frag_b_pair(uint32_t base_smem,
                                               int col0,
                                               int st,
                                               int lane,
                                               uint32_t (&b0)[2],
                                               uint32_t (&b1)[2]) {
    const int m = lane >> 3;
    const int r = col0 + (lane & 7) + ((m >> 1) << 3);
    uint32_t addr = base_smem + swz_chunk<KB>(r, 2 * st + (m & 1));
    uint32_t f[4];
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(f[0]), "=r"(f[1]), "=r"(f[2]), "=r"(f[3])
                 : "r"(addr));
    b0[0] = f[0];
    b0[1] = f[1];
    b1[0] = f[2];
    b1[1] = f[3];
}

__device__ __forceinline__ void mma16832_e4m3(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    const uint32_t unit = 0x7f7f7f7fu;
    const uint16_t z = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(unit), "h"(z), "h"(z), "r"(unit),
          "h"(z), "h"(z));
#elif __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void)d;
    (void)a;
    (void)b;
#endif
}

template <int BM_, int BN_, int WM_, int WN_, int ST_, int KB_>
struct QmmaCfg {
    static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_, ST = ST_, KB = KB_;
    static constexpr int NT = 32 * WM * WN;
    static constexpr int RM = BM / WM / 16;
    static constexpr int NW = BN / WN / 8;
    static constexpr int SPS = KB / 32;
    static constexpr int STAGE = (BM + BN) * KB;
    static constexpr int SMEM = ST * STAGE;
};

using QmmaMid = QmmaCfg<64, 128, 2, 4, 3, 64>;   // 36 KiB SMEM, 256 threads, 32 acc regs/thread (M = 17..128)
using QmmaBig = QmmaCfg<128, 128, 4, 2, 3, 64>;  // 48 KiB SMEM, 256 threads, 64 acc regs/thread (M > 128)

template <class C>
__device__ __forceinline__ void qmma_body(const QmmaArgs p) {
    extern __shared__ __align__(128) uint8_t smem[];
    const int2 tile = qmm_frag::tile_of(static_cast<int>(blockIdx.x), p.M, p.N, C::BM, C::BN, 8);
    const int row0 = tile.x;
    const int col0 = tile.y;
    if (row0 >= p.M || col0 >= p.N) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wrow = (warp / C::WN) * C::RM * 16;
    const int wcol = (warp % C::WN) * C::NW * 8;

    const int valid = min(C::BM, p.M - row0);
    const int cvalid = min(C::BN, p.N - col0);
    const int stages = (p.K + C::KB - 1) / C::KB;
    const uint8_t* A = p.x_fp8 + static_cast<size_t>(row0) * static_cast<size_t>(p.K);
    const uint8_t* W = p.w_fp8 + static_cast<size_t>(col0) * static_cast<size_t>(p.K);
    const uint32_t base = tf_common::smem(smem);

    float acc[C::RM][C::NW][4];
#pragma unroll
    for (int i = 0; i < C::RM; ++i)
#pragma unroll
        for (int j = 0; j < C::NW; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.0f;

    auto load_stage = [&](int st) {
        const uint32_t sA = base + static_cast<uint32_t>((st % C::ST) * C::STAGE);
        const uint32_t sW = sA + static_cast<uint32_t>(C::BM * C::KB);
        const int bytes = min(C::KB, p.K - st * C::KB);
        stage_fp8_rows<C::KB, C::BM, C::NT>(sA, A + st * C::KB, p.K, valid, bytes, tid);
        stage_fp8_rows<C::KB, C::BN, C::NT>(sW, W + st * C::KB, p.K, cvalid, bytes, tid);
    };

#pragma unroll
    for (int st = 0; st < C::ST - 1; ++st) {
        if (st < stages) load_stage(st);
        tf_common::cp_commit();
    }

    for (int st = 0; st < stages; ++st) {
        tf_common::cp_wait<C::ST - 2>();
        __syncthreads();
        const int nxt = st + C::ST - 1;
        if (nxt < stages) load_stage(nxt);
        tf_common::cp_commit();

        const uint32_t sA = base + static_cast<uint32_t>((st % C::ST) * C::STAGE);
        const uint32_t sW = sA + static_cast<uint32_t>(C::BM * C::KB);
        const int steps = min(C::SPS, (p.K - st * C::KB) >> 5);
#pragma unroll
        for (int k = 0; k < C::SPS; ++k) {
            if (k >= steps) break;
            uint32_t af[C::RM][4];
            uint32_t bf[C::NW][2];
#pragma unroll
            for (int i = 0; i < C::RM; ++i) ld_frag_a<C::KB>(sA, wrow + 16 * i, k, lane, af[i]);
#pragma unroll
            for (int j = 0; j < C::NW / 2; ++j)
                ld_frag_b_pair<C::KB>(sW, wcol + 16 * j, k, lane, bf[2 * j], bf[2 * j + 1]);
#pragma unroll
            for (int i = 0; i < C::RM; ++i)
#pragma unroll
                for (int j = 0; j < C::NW; ++j) mma16832_e4m3(acc[i][j], af[i], bf[j]);
        }
    }
    tf_common::cp_wait<0>();

    // Per-row x_scale[row] * per-col w_scale[col] -> BF16 epilogue.
    float ws_pair[C::NW][2];
#pragma unroll
    for (int j = 0; j < C::NW; ++j) {
        const int col = col0 + wcol + j * 8 + t * 2;
        ws_pair[j][0] = (col < p.N) ? p.w_scale[col] : 0.0f;
        ws_pair[j][1] = (col + 1 < p.N) ? p.w_scale[col + 1] : 0.0f;
    }

#pragma unroll
    for (int i = 0; i < C::RM; ++i) {
#pragma unroll
        for (int c = 0; c < 4; c += 2) {
            const int row = row0 + wrow + i * 16 + g + 8 * (c >> 1);
            if (row >= p.M) continue;
            const float xs = p.x_scale[row];
            __nv_bfloat16* yrow = p.y + static_cast<size_t>(row) * static_cast<size_t>(p.y_rs);
#pragma unroll
            for (int j = 0; j < C::NW; ++j) {
                const int col = col0 + wcol + j * 8 + t * 2;
                if (col >= p.N) continue;
                const float v0 = acc[i][j][c] * (xs * ws_pair[j][0]);
                const float v1 = acc[i][j][c + 1] * (xs * ws_pair[j][1]);
                if (col + 1 < p.N && ((reinterpret_cast<uintptr_t>(yrow + col) & 3u) == 0u)) {
                    *reinterpret_cast<__nv_bfloat162*>(yrow + col) = __floats2bfloat162_rn(v0, v1);
                } else {
                    yrow[col] = __float2bfloat16_rn(v0);
                    if (col + 1 < p.N) yrow[col + 1] = __float2bfloat16_rn(v1);
                }
            }
        }
    }
}

}  // namespace dsv41_engram_fp8

extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_engram_quant_fp8(const __nv_bfloat16* __restrict__ w_bf16,
                          uint8_t* __restrict__ w_fp8,
                          float* __restrict__ w_scale,
                          int rows,
                          int K) {
    dsv41_engram_fp8::quant_bf16_rows_body(w_bf16, K, w_fp8, w_scale, rows, K);
}

extern "C" __global__ void __launch_bounds__(256)
tf_dsv41_engram_quant_x_fp8(const __nv_bfloat16* __restrict__ x_bf16,
                            long long x_rs,
                            uint8_t* __restrict__ x_fp8,
                            float* __restrict__ x_scale,
                            int rows,
                            int K) {
    dsv41_engram_fp8::quant_bf16_rows_body(x_bf16, x_rs, x_fp8, x_scale, rows, K);
}

extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_engram_fp8_decode_r1(const dsv41_engram_fp8::DecodeArgs a) {
    dsv41_engram_fp8::decode_body<1, true, 4, 2>(a);
}

extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_engram_fp8_decode_r2(const dsv41_engram_fp8::DecodeArgs a) {
    dsv41_engram_fp8::decode_body<2, true, 4, 2>(a);
}

extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_engram_fp8_decode_r3(const dsv41_engram_fp8::DecodeArgs a) {
    dsv41_engram_fp8::decode_body<3, true, 4, 2>(a);
}

extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_engram_fp8_decode_r4(const dsv41_engram_fp8::DecodeArgs a) {
    dsv41_engram_fp8::decode_body<4, true, 4, 2>(a);
}

extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_engram_fp8_decode_r6(const dsv41_engram_fp8::DecodeArgs a) {
    dsv41_engram_fp8::decode_body<6, false, 4, 1>(a);
}

extern "C" __global__ void __launch_bounds__(128, 4)
tf_dsv41_engram_fp8_decode_r8(const dsv41_engram_fp8::DecodeArgs a) {
    dsv41_engram_fp8::decode_body<8, false, 2, 1>(a);
}

extern "C" __global__ void __launch_bounds__(128, 3)
tf_dsv41_engram_fp8_decode_r16(const dsv41_engram_fp8::DecodeArgs a) {
    dsv41_engram_fp8::decode_body<16, false, 2, 1>(a);
}

extern "C" __global__ void __launch_bounds__(256, 2)
tf_dsv41_engram_fp8_qmma_mid(const dsv41_engram_fp8::QmmaArgs p) {
    dsv41_engram_fp8::qmma_body<dsv41_engram_fp8::QmmaMid>(p);
}

extern "C" __global__ void __launch_bounds__(256, 2)
tf_dsv41_engram_fp8_qmma_big(const dsv41_engram_fp8::QmmaArgs p) {
    dsv41_engram_fp8::qmma_body<dsv41_engram_fp8::QmmaBig>(p);
}
