// TF_DSV41_PF_DENSE_JOIN: pfdense's 8-bit GEMM with a 256-row tile, and one rotation for two products of the same rows, the bytes of
// pfd_fp8_body and pfd_rot_quant_e4m3_body (pfdense.cuh).
// From jayleaton/deepseek-v41-tensorfold-spark (Copyright 2026 Jay Leaton, Apache-2.0), there adapted from
// MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks (Apache-2.0, patches 0026 and 0032). Changed here: without the 16-bit sums (they
// round), the single rotation and the paired one's path past 5,120 columns.
#pragma once
#include <cuda_fp8.h>
#include "pfdense.cuh"
#include "pfdense_fp8_dec.cuh"
#include "rot_quant_fast.cuh"

namespace dsv41_pfd {

// -- shapes: host twin kernels_pfd_join.zig -----------------------------------------------------------------
namespace fp8 {
constexpr int BM = 128, WM = 4, WN = 2, NW = WM * WN, THREADS = NW * 32, MT = BM / (WM * 16), NT = 8 / WN;
constexpr int BM256 = 256, WM256 = 8, WN256 = 2, THREADS256 = WM256 * WN256 * 32, NST256 = 3;
constexpr int K_STEP = 64, KT16 = K_STEP / 16, KQ = K_STEP / 32, CPR = K_STEP / 16, NST = 2;
constexpr int ROT_THREADS = 256;                       // the rotations: one CTA a row
constexpr int ES = 132;                                // epilogue plane row stride (floats)

template <int K2, int BM_ = BM, int WM_ = WM, int WN_ = WN, int NST_ = NST>
struct Lay {
    static constexpr int BM = BM_, WM = WM_, WN = WN_, NST = NST_;
    static constexpr int NW = WM * WN, THREADS = NW * 32, MT = BM / (WM * 16), NT = 8 / WN;
    static constexpr int TW = 4 * K2;
    static constexpr int A_BYTES = BM * K_STEP;
    static constexpr int W_BYTES = KT16 * 8 * TW * 4;
    static constexpr int STAGE = A_BYTES + W_BYTES;
    static constexpr int RING = NST * STAGE;
    static constexpr int BBUF = KT16 * 8 * 32 * 8;    // decoded e4m3 B fragments of a stage: 256 B a tile
    static constexpr int SMEM = RING + 2 * BBUF;      // K2 8, 10, 12: 40,960, 43,008, 45,056 B; 256 rows: 77,824, 80,896, 83,968 B
    static constexpr int W_CHUNKS = KT16 * 8 * K2;     // 16-byte chunks of a stage's words
    static constexpr int TPW = KT16 * 8 / NW;          // tiles a warp decodes a stage
    static_assert(A_BYTES % 16 == 0 && STAGE % 16 == 0 && SMEM <= 101376, "16-byte stages fit 99 KiB");
    static_assert(WM * 16 * ES * 4 <= SMEM, "the epilogue plane fits the ring");
    static_assert(BM % (WM * 16) == 0 && 8 % WN == 0 && (NST == 2 || NST == 3), "warp grid and ring");
    static_assert(W_CHUNKS <= 2 * THREADS && (BM * CPR) % THREADS == 0, "loads");
    static_assert((KT16 * 8) % NW == 0 && TPW % 2 == 0 && TPW <= 2 * KQ && K2 % 2 == 0 && K2 <= 12,
                  "tile pairs; lanes K2 4-12");
};
}  // namespace fp8

// d += a @ b over k32: a [16 x 32] e4m3 row-major, b [32 x 8] e4m3 col-major.
__device__ __forceinline__ void mma16832_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1; __trap();
#endif
}

__device__ __forceinline__ void st_cs_u2(uint2* p, uint2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ void st_cs_f4(float4* p, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
#else
    *p = v;
#endif
}

__device__ __forceinline__ void rot_quant_unpack16(uint2 u, int x_dtype, float (&v)[4]) {
    if (x_dtype == 1) {
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else {
        const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    }
}

__device__ __forceinline__ void rot_quant_block(float (&v)[4], const half* __restrict__ suh, int col, half* xh,
                                                int lane, float& amax) {
    const uint2 su = __ldg(reinterpret_cast<const uint2*>(suh + col));
    const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&su.x));
    const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&su.y));
    v[0] *= sa.x; v[1] *= sa.y; v[2] *= sb.x; v[3] *= sb.y;
    fwht128(v, lane);
    const half2 h0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
    const half2 h1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
    *reinterpret_cast<half2*>(xh + col) = h0;
    *reinterpret_cast<half2*>(xh + col + 2) = h1;
    const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
}

__device__ __forceinline__ void rot_quant_finish(const half* xh, float* red, float amax, uint8_t* __restrict__ x8,
                                                 float* __restrict__ xsc, int row, int K, int warp, int lane) {
    constexpr int NWR = fp8::ROT_THREADS / 32;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) red[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = lane < NWR ? red[lane] : 0.f;
#pragma unroll
        for (int off = NWR / 2; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) {
            const float sc = fmaxf(m, 1e-12f) / 448.f;
            red[0] = 1.f / sc;
            xsc[row] = sc;
        }
    }
    __syncthreads();
    const float inv = red[0];
    uint8_t* orow = x8 + (size_t)row * K;
    const int q = lane & 3, base = lane & ~3;
    // a warp 128 columns a pass (K % 128 == 0: warp-uniform); 4 lanes a k16 group
    for (int col = threadIdx.x * 4; col < K; col += fp8::ROT_THREADS * 4) {
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(xh + col));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(xh + col + 2));
        const uint32_t p = e4m3x4_f32(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
        const uint32_t pa = __shfl_sync(0xffffffffu, p, base | (q >> 1));        // columns 4 (q / 2) ..
        const uint32_t pb = __shfl_sync(0xffffffffu, p, base | ((q >> 1) + 2));  // columns 8 + 4 (q / 2) ..
        *reinterpret_cast<uint32_t*>(orow + col) = __byte_perm(pa, pb, (q & 1) ? 0x7632 : 0x5410);
    }
}

// Paired rot_quant for two sibling projections sharing x [M, K] (f16/bf16, K <= 5120, distinct suh, bit-exact).
__device__ __forceinline__ void rot_quant2_body(const void* __restrict__ x, int x_dtype, const half* __restrict__ suh0,
                                                const half* __restrict__ suh1, uint8_t* __restrict__ x8_0,
                                                float* __restrict__ xsc_0, uint8_t* __restrict__ x8_1,
                                                float* __restrict__ xsc_1, int M, int K) {
    __shared__ float red[2][fp8::ROT_THREADS / 32];
    const int row = blockIdx.x;
    if (row >= M) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint16_t* xrow = static_cast<const uint16_t*>(x) + (size_t)row * K;
    auto pack = [](float a, float b, float c, float d, float inv, int ln) {
        const uint32_t p = e4m3x4_f32(a * inv, b * inv, c * inv, d * inv);
        const int q = ln & 3, base = ln & ~3;
        const uint32_t pa = __shfl_sync(0xffffffffu, p, base | (q >> 1));
        const uint32_t pb = __shfl_sync(0xffffffffu, p, base | ((q >> 1) + 2));
        return __byte_perm(pa, pb, (q & 1) ? 0x7632 : 0x5410);
    };
    auto store = [](uint32_t* dst, uint32_t v) { *dst = v; };
    if (x_dtype == 1)
        dsv41_rot::pair_fast<true, true>(xrow, suh0, suh1, x8_0 + (size_t)row * K, x8_1 + (size_t)row * K,
                                         xsc_0 + row, xsc_1 + row, red, K, warp, lane, pack, store);
    else
        dsv41_rot::pair_fast<false, true>(xrow, suh0, suh1, x8_0 + (size_t)row * K, x8_1 + (size_t)row * K,
                                          xsc_0 + row, xsc_1 + row, red, K, warp, lane, pack, store);
}

// out [M, N] = (x8 [M, K] * xsc) through the trellis (a.xh: x8); pfd_kernel's raster, ring and decode pipeline.
template <int K2, bool LANES, int BM_ = fp8::BM, int WM_ = fp8::WM, int WN_ = fp8::WN, int NST_ = fp8::NST>
__device__ __forceinline__ void fp8_body(const Args& a, const float* __restrict__ xsc, int cs_out_flag) {
    using L = fp8::Lay<K2, BM_, WM_, WN_, NST_>;
    constexpr int BM = L::BM, MT = L::MT, NT = L::NT, NST = L::NST, K_STEP = fp8::K_STEP;
    constexpr int CPR = fp8::CPR, THREADS = L::THREADS, TW = L::TW;
    extern __shared__ __align__(128) unsigned char smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wm = warp / L::WN, wn = warp % L::WN;
    const int g = lane >> 2, t = lane & 3;
    const int M = a.M, K = a.K, NB = a.N >> 7, S = K / K_STEP;

    // grouped raster (pfd_kernel's): `group` row tiles a band, column blocks within it
    const int pid = blockIdx.x, nm = (M + BM - 1) / BM;
    const int per = a.group * NB, first = (pid / per) * a.group;
    const int rows = min(nm - first, a.group);
    const int pm = first + (pid % per) % rows, pn = (pid % per) / rows;
    const int m0 = pm * BM;
    const uint32_t* Tb = a.T + (size_t)pn * a.stride_nb;
    const uint8_t* x8 = static_cast<const uint8_t*>(a.xh);
    unsigned char* bdec = smem + L::RING;
    const uint32_t smem_u32 = tf_common::smem(smem);
    constexpr int NA = BM * CPR / THREADS;
    constexpr int NW_T = (L::W_CHUNKS + THREADS - 1) / THREADS;
    const uint8_t* a_ptr[NA];
    const uint32_t* w_ptr[NW_T];
    uint32_t a_dst[NA];
    uint32_t w_dst[NW_T];
    bool a_ok[NA];
    bool w_en[NW_T];
#pragma unroll
    for (int u = 0; u < NA; ++u) {
        const int i = (int)threadIdx.x + u * THREADS, r = i / CPR, c = i % CPR;
        a_ok[u] = m0 + r < M;
        a_ptr[u] = x8 + (size_t)(a_ok[u] ? m0 + r : 0) * (size_t)K + c * 16;
        a_dst[u] = (uint32_t)(r * K_STEP + swz<CPR>(r, c) * 16);
    }
#pragma unroll
    for (int u = 0; u < NW_T; ++u) {
        const int i = (int)threadIdx.x + u * THREADS;
        const int kk = i / (8 * K2), q = i % (8 * K2);
        w_en[u] = (L::W_CHUNKS >= (u + 1) * THREADS) || (i < L::W_CHUNKS);
        w_ptr[u] = w_en[u] ? Tb + (size_t)kk * (size_t)a.stride_k + q * 4 : Tb;
        w_dst[u] = (uint32_t)L::A_BYTES + (uint32_t)(kk * 8 * TW + q * 4) * 4u;
    }
    const size_t w_stride = (size_t)fp8::KT16 * (size_t)a.stride_k;
    const int ti_base = warp * L::TPW;
    FastLanes<K2> fl[L::TPW / 2];
    if constexpr (LANES) {
#pragma unroll
        for (int p = 0; p < L::TPW / 2; ++p) fl[p] = FastLanes<K2>(ti_base + 2 * p, lane);
    }
    const FastStrip<K2> fs(lane);
    const uint32_t ldm_r0 = (uint32_t)((wm * MT) * 16 + (lane & 15));
    uint32_t ldm_ao[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int r = (int)ldm_r0 + mt * 16;
        ldm_ao[mt] = (uint32_t)(r * K_STEP + swz<CPR>(r, lane >> 4) * 16);
    }
    auto issue_a = [&](uint32_t st_off) {
        const uint32_t st = smem_u32 + st_off;
#pragma unroll
        for (int u = 0; u < NA; ++u) {
            tf_common::cp16z(st + a_dst[u], a_ptr[u], a_ok[u]);
            a_ptr[u] += K_STEP;
        }
    };
    auto issue_w = [&](uint32_t st_off) {
        const uint32_t st = smem_u32 + st_off;
#pragma unroll
        for (int u = 0; u < NW_T; ++u) {
            if (w_en[u]) {
                tf_common::cp16z(st + w_dst[u], w_ptr[u], true);
                w_ptr[u] += w_stride;
            }
        }
    };

    float acc[MT][2 * NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 2 * NT; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;

    // prologue (pfd_kernel's): W(0) in slot NST - 1, then G_s = {A(s), W(s + 1)}; B(0) decoded into buffer 0
    if (S > 0) issue_w((uint32_t)(NST - 1) * (uint32_t)L::STAGE);
    cp_commit();
#pragma unroll
    for (int p = 0; p < NST - 1; ++p) {
        if (p < S) issue_a((uint32_t)p * (uint32_t)L::STAGE);
        if (p + 1 < S) issue_w((uint32_t)p * (uint32_t)L::STAGE);
        cp_commit();
    }
    cp_wait<NST - 1>();
    bar_sync();
    if (S > 0) {
        uint2* D0 = reinterpret_cast<uint2*>(bdec) + ti_base * 32 + lane;
        const unsigned char* W0 = smem + (NST - 1) * L::STAGE + L::A_BYTES;
#pragma unroll
        for (int p = 0; p < L::TPW / 2; ++p) {
            uint2 f0, f1;
            e4m3_pair<K2, LANES>(W0, ti_base + 2 * p, fl[p], fs, lane, f0, f1);
            D0[2 * p * 32] = f0;
            D0[(2 * p + 1) * 32] = f1;
        }
    }

    uint32_t cur_off = 0u, fill_off = (uint32_t)(NST - 1) * (uint32_t)L::STAGE, b_off = 0u;
    constexpr uint32_t RING_END = (uint32_t)L::RING;
#pragma unroll 1
    for (int s = 0; s < S; ++s) {
        cp_wait<NST - 2>();  // G_s landed: A(s), W(s + 1)
        bar_sync();          // ... for every thread; B(s) decoded; iteration s - 1 done with slot `fill`
        const uint32_t st_u32 = smem_u32 + cur_off;
        const uint2* D = reinterpret_cast<const uint2*>(bdec + b_off) + wn * NT * 32 + lane;
        const unsigned char* Wn = smem + (s + 1 < S ? cur_off : fill_off) + L::A_BYTES;
        uint2* Dn = reinterpret_cast<uint2*>(bdec + (b_off ^ (uint32_t)L::BBUF)) + ti_base * 32 + lane;
        const int f = s + NST - 1;
        if constexpr (L::TPW == 2 && NT >= 4 && (K2 == 8 || K2 == 10 || K2 == 12)) {
            DecStep<K2, LANES> ds;
#pragma unroll
            for (int kq = 0; kq < fp8::KQ; ++kq) {
                uint32_t af[MT][4];
                const uint32_t k_xor = (uint32_t)kq * 32u;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) qmm_frag::ldmatrix4(af[mt], st_u32 + (ldm_ao[mt] ^ k_xor));
                uint2 b0 = D[((2 * kq) * 8) * 32], b1 = D[((2 * kq + 1) * 8) * 32];
                if (kq == 0) {
                    if (f < S) issue_a(fill_off);
                    if (f + 1 < S) issue_w(fill_off);
                    cp_commit();
                }
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    uint2 n0, n1;
                    if (nt + 1 < NT) {
                        n0 = D[((2 * kq) * 8 + nt + 1) * 32];
                        n1 = D[((2 * kq + 1) * 8 + nt + 1) * 32];
                    }
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        mma16832_e4m3(acc[mt][2 * nt], af[mt], b0.x, b1.x);
                        mma16832_e4m3(acc[mt][2 * nt + 1], af[mt], b0.y, b1.y);
                    }
                    if (kq == 0 && nt == 0) ds.load(Wn, ti_base, fl[0], fs);
                    else if (kq == 0 && nt == 1) ds.prep(fl[0], fs, lane);
                    else if (kq == 0 && nt == 2) ds.t0_lo();
                    else if (kq == 0 && nt == 3) ds.t0_hi(Dn);
                    else if (kq == 1 && nt == 0) ds.t1_a(Wn, ti_base, fs);
                    else if (kq == 1 && nt == 1) ds.t1_b(fs, Dn);
                    else if (kq == 1 && nt == 2) ds.t1_c();
                    else if (kq == 1 && nt == 3) ds.t1_d(Dn);
                    if (nt + 1 < NT) { b0 = n0; b1 = n1; }
                }
            }
        } else {
            if (f < S) issue_a(fill_off);
            if (f + 1 < S) issue_w(fill_off);
            cp_commit();
#pragma unroll
            for (int kq = 0; kq < fp8::KQ; ++kq) {
                if (L::TPW == 2 && kq == 1 && s + 1 < S) {
                    uint2 n0, n1;
                    e4m3_pair<K2, LANES>(Wn, ti_base, fl[0], fs, lane, n0, n1);
                    Dn[0] = n0;
                    Dn[32] = n1;
                }
                uint32_t af[MT][4];
                const uint32_t k_xor = (uint32_t)kq * 32u;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) qmm_frag::ldmatrix4(af[mt], st_u32 + (ldm_ao[mt] ^ k_xor));
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    if (L::TPW > 2 && 2 * kq < L::TPW && nt == 1) {
                        uint2 n0, n1;
                        e4m3_pair<K2, LANES>(Wn, ti_base + 2 * kq, fl[L::TPW >= 4 ? kq : 0], fs, lane, n0, n1);
                        Dn[2 * kq * 32] = n0;
                        Dn[(2 * kq + 1) * 32] = n1;
                    }
                    const uint2 b0 = D[((2 * kq) * 8 + nt) * 32];
                    const uint2 b1 = D[((2 * kq + 1) * 8 + nt) * 32];
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt) {
                        mma16832_e4m3(acc[mt][2 * nt], af[mt], b0.x, b1.x);
                        mma16832_e4m3(acc[mt][2 * nt + 1], af[mt], b0.y, b1.y);
                    }
                }
            }
        }
        b_off ^= (uint32_t)L::BBUF;
        fill_off = cur_off;
        cur_off += (uint32_t)L::STAGE;
        if (cur_off == RING_END) cur_off = 0u;
    }
    cp_wait<0>();
    bar_sync();   // the ring becomes the epilogue's fp32 plane

    // epilogue, an m16 tile a round: plane [64][ES] fp32, then a warp a row: Hadamard, * xsc * svh * HAD_SCALE
    float* E = reinterpret_cast<float*>(smem);
    const int col_n = pn * 128 + 4 * lane;
    float sv[4], bb[4] = {0.f, 0.f, 0.f, 0.f};
    const bool has_bias = a.bias != nullptr;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float2 s2 = __half22float2(*reinterpret_cast<const half2*>(static_cast<const half*>(a.svh) + col_n + 2 * h));
        sv[2 * h] = s2.x * HAD_SCALE;
        sv[2 * h + 1] = s2.y * HAD_SCALE;
        if (has_bias) {
            const float2 b2 = __half22float2(*reinterpret_cast<const half2*>(static_cast<const half*>(a.bias) + col_n + 2 * h));
            bb[2 * h] = b2.x;
            bb[2 * h + 1] = b2.y;
        }
    }
    const bool vec4 = (a.o_stride & 3) == 0;
    const bool cs_out = cs_out_flag != 0;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt > 0) bar_sync();   // the previous round's readers are done with the plane
#pragma unroll
        for (int j = 0; j < 2 * NT; ++j) {
            const int col = 16 * (wn * NT + (j >> 1)) + 8 * (j & 1) + 2 * t;
            const int r0 = wm * 16 + g;
            *reinterpret_cast<float2*>(E + r0 * fp8::ES + col) = make_float2(acc[mt][j][0], acc[mt][j][1]);
            *reinterpret_cast<float2*>(E + (r0 + 8) * fp8::ES + col) = make_float2(acc[mt][j][2], acc[mt][j][3]);
        }
        bar_sync();
        for (int rr = warp; rr < L::WM * 16; rr += L::NW) {
            const long long row = m0 + ((rr >> 4) * MT + mt) * 16 + (rr & 15);
            if (row >= M) continue;   // warp-uniform: fwht128's shuffles see the full warp
            const float rs = xsc[row];
            const float4 e4 = *reinterpret_cast<const float4*>(E + rr * fp8::ES + 4 * lane);
            float v[4] = {e4.x, e4.y, e4.z, e4.w};
            fwht128(v, lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float s = sv[j] * rs;
                v[j] = has_bias ? __fmaf_rn(v[j], s, bb[j]) : __fmul_rn(v[j], s);
            }
            const long long at0 = row * a.o_stride + col_n;
            if (a.out_type == OUT_BF16 && vec4 && (reinterpret_cast<size_t>(a.out) & 7u) == 0u) {
                const __nv_bfloat162 p[2] = {__floats2bfloat162_rn(v[0], v[1]), __floats2bfloat162_rn(v[2], v[3])};
                uint2* dst = reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(a.out) + at0);
                if (cs_out) st_cs_u2(dst, *reinterpret_cast<const uint2*>(p));
                else *dst = *reinterpret_cast<const uint2*>(p);
            } else if (a.out_type != OUT_F32 && a.out_type != OUT_BF16 && vec4 &&
                       (reinterpret_cast<size_t>(a.out) & 7u) == 0u) {
                const half2 p[2] = {__floats2half2_rn(v[0], v[1]), __floats2half2_rn(v[2], v[3])};
                uint2* dst = reinterpret_cast<uint2*>(static_cast<half*>(a.out) + at0);
                if (cs_out) st_cs_u2(dst, *reinterpret_cast<const uint2*>(p));
                else *dst = *reinterpret_cast<const uint2*>(p);
            } else if (a.out_type == OUT_F32 && vec4 && (reinterpret_cast<size_t>(a.out) & 15u) == 0u) {
                float4* dst = reinterpret_cast<float4*>(static_cast<float*>(a.out) + at0);
                if (cs_out) st_cs_f4(dst, make_float4(v[0], v[1], v[2], v[3]));
                else *dst = make_float4(v[0], v[1], v[2], v[3]);
            } else {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const long long at = at0 + 2 * h;
                    const float v0 = v[2 * h], v1 = v[2 * h + 1];
                    if (a.out_type == OUT_F32) {
                        *reinterpret_cast<float2*>(static_cast<float*>(a.out) + at) = make_float2(v0, v1);
                    } else if (a.out_type == OUT_BF16) {
                        *reinterpret_cast<__nv_bfloat162*>(static_cast<__nv_bfloat16*>(a.out) + at) =
                            __floats2bfloat162_rn(v0, v1);
                    } else {
                        *reinterpret_cast<half2*>(static_cast<half*>(a.out) + at) = __floats2half2_rn(v0, v1);
                    }
                }
            }
        }
    }
}

}  // namespace dsv41_pfd
