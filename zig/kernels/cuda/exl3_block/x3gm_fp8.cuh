#pragma once

// Native sm_89+ / sm_121 FP8 E4M3 Tensor Core (QMMA.16832) routed-MoE prefill for x3gm.
// Supports all 7 EXL3 half-bit widths K2 in {3, 4, 5, 6, 7, 8, 10} dynamically per expert
// (including mixed-width layers), reusing x3gm3 decode_a3 + epilogue math.

#include <cuda_fp8.h>

namespace dsv41_x3gm {

__device__ __forceinline__ uint32_t cvt_f16x2_e4m3x4(uint32_t h01, uint32_t h23) {
#if __CUDA_ARCH__ >= 890
    uint16_t e01, e23;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e01) : "r"(h01));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e23) : "r"(h23));
    return (uint32_t)e01 | ((uint32_t)e23 << 16);
#else
    (void)h01;
    (void)h23;
    return 0u;
#endif
}

// Decode two consecutive K-tiles (k=0..15 and k=16..31) of one 16-col output tile into an m16n8k32 E4M3 A fragment.
// Lane L = 4*g + t holds k-elements {2t, 2t+1, 2t+8, 2t+9} for each 16-element K-chunk, matching k16-permuted X8.
template <int K2>
__device__ __forceinline__ void decode_a3_e4m3(const uint32_t* tile0, const uint32_t* tile1,
                                               const LaneMap<K2>& m, uint32_t (&a)[4]) {
    uint32_t f[4];
    decode_a3<K2>(tile0, m, f);
    a[0] = cvt_f16x2_e4m3x4(f[0], f[2]);
    a[1] = cvt_f16x2_e4m3x4(f[1], f[3]);
    decode_a3<K2>(tile1, m, f);
    a[2] = cvt_f16x2_e4m3x4(f[0], f[2]);
    a[3] = cvt_f16x2_e4m3x4(f[1], f[3]);
}

__device__ __forceinline__ void mma16832_e4m3(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if __CUDA_ARCH__ >= 890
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

template <int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR>
struct CfgFp8 {
    static constexpr int BM = NG * 8, WPM = NB / MTL, W = MATS * WPM, THREADS = W * 32;
    static constexpr int CPR = KS, LDA = KS * 16, TW = 4 * K2;
    static constexpr int LDE = 132, ER = NGR * 8, ROUNDS = NG / NGR;
    static constexpr size_t A_BYTES = (size_t)XM * BM * LDA * sizeof(uint8_t);
    static constexpr size_t W_BYTES = (size_t)MATS * KS * NB * TW * sizeof(uint32_t);
    static constexpr size_t STAGE = A_BYTES + W_BYTES;
    static constexpr size_t RING = (size_t)NSA * STAGE;
    static constexpr size_t EPI = (size_t)MATS * ER * LDE * sizeof(float);
    static constexpr size_t SMEM = RING > EPI ? RING : EPI;
    // what a block needs beside its ring; at 128 members counted: the driver's 1,024 bytes, two row lists, the items' words.
    // It cuts down's 4-bit ring from four stages to three, and two blocks fit an SM (four were 64 bytes too many)
    static constexpr size_t BESIDE = BM == 128 ? 1024 + 2 * BM * sizeof(int) + 64 : 1536;
    static constexpr int MINB = 2 * (SMEM + BESIDE) <= 102400 && THREADS <= 256 && MTL * NG <= 16 ? 2 : 1;
    static_assert(KS == 4 || KS == 8, "FP8 x3gm requires KS in {4, 8}");
    static_assert(NG % 2 == 0 && NG % NGR == 0 && NGR % 2 == 0 && NB % MTL == 0, "tiling");
    static_assert(A_BYTES % 16 == 0 && (TW * 4) % 16 == 0, "16-byte stages");
    static_assert(XM == 1 || XM == MATS, "one shared input or one a matrix");
};

template <int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR>
struct Ring2Fp8 {
    static constexpr bool fits2(int n) {
        return 2 * (CfgFp8<MATS, XM, K2, MTL, NG, KS, 2, NGR>::STAGE * (size_t)n + CfgFp8<MATS, XM, K2, MTL, NG, KS, 2, NGR>::BESIDE) <= 102400;
    }
    static constexpr int cut(int n) { return n <= 2 || fits2(n) ? n : cut(n - 1); }
    static constexpr int value = CfgFp8<MATS, XM, 4, MTL, NG, KS, NSA, NGR>::MINB == 2 ? cut(NSA) : NSA;
};

template <int MATS, int XM, int MTL, int NG, int KS, int NSA, int NGR>
struct Smem2Fp8 {
#define GM2_FP8_SM(K) CfgFp8<MATS, XM, K, MTL, NG, KS, Ring2Fp8<MATS, XM, K, MTL, NG, KS, NSA, NGR>::value, NGR>::SMEM,
    static constexpr size_t list[GM2_NWIDTHS] = {GM2_WIDTHS(GM2_FP8_SM)};
#undef GM2_FP8_SM
    static constexpr size_t max_from(int i) {
        return i == GM2_NWIDTHS ? 0 : (list[i] > max_from(i + 1) ? list[i] : max_from(i + 1));
    }
    static constexpr size_t SMEM = max_from(0);
    static constexpr int THREADS = CfgFp8<MATS, XM, 4, MTL, NG, KS, NSA, NGR>::THREADS;
    static constexpr int MINB = 2 * (SMEM + CfgFp8<MATS, XM, 4, MTL, NG, KS, NSA, NGR>::BESIDE) <= 102400 && THREADS <= 256 && MTL * NG <= 16 ? 2 : 1;
};

template <int N8, int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR, typename LoadFn, typename SideFn>
__device__ __forceinline__ void kloop3_fp8(float (&acc)[MTL][NG][4], const unsigned char* smem, int S, int xmat,
                                           int mat, int slice, int lr, int lc, const LaneMap<K2>& map,
                                           LoadFn&& load_stage, SideFn&& side) {
    using C = CfgFp8<MATS, XM, K2, MTL, NG, KS, NSA, NGR>;
    constexpr int BM = C::BM, LDA = C::LDA, CPR = C::CPR, TW = C::TW, PAIRS = N8 / 2;
#pragma unroll
    for (int s = 0; s < NSA - 1; ++s) {
        if (s < S) load_stage(s);
        cp_commit();
    }
    cp_wait<NSA - 2>();
    __syncthreads();
    for (int s = 0; s < S; ++s) {
        side(s);
        if (s + NSA - 1 < S) load_stage(s + NSA - 1);
        cp_commit();
        const unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
        const uint8_t* A = reinterpret_cast<const uint8_t*>(st) + (size_t)xmat * BM * LDA;
        const uint32_t* Wd = reinterpret_cast<const uint32_t*>(st + C::A_BYTES) + (size_t)mat * KS * NB * TW +
                             slice * MTL * TW;
#pragma unroll
        for (int kp = 0; kp < KS / 2; ++kp) {
            uint32_t af[MTL][4];
#pragma unroll
            for (int l = 0; l < MTL; ++l) {
                decode_a3_e4m3<K2>(Wd + ((2 * kp) * NB + l) * TW, Wd + ((2 * kp + 1) * NB + l) * TW, map, af[l]);
            }
            const int chunk = swz<CPR>(lr, kp * 2 + lc);
#pragma unroll
            for (int np = 0; np < PAIRS; ++np) {
                uint32_t b[4];
                ldmatrix4(b, A + (16 * np + lr) * LDA + chunk * 16);
                const uint32_t b01[2] = {b[0], b[1]}, b23[2] = {b[2], b[3]};
#pragma unroll
                for (int l = 0; l < MTL; ++l) {
                    mma16832_e4m3(acc[l][2 * np], af[l], b01);
                    mma16832_e4m3(acc[l][2 * np + 1], af[l], b23);
                }
            }
            if constexpr ((N8 & 1) != 0) {
                uint32_t b[2];
                ldmatrix2(b, A + (16 * PAIRS + lr) * LDA + chunk * 16);
#pragma unroll
                for (int l = 0; l < MTL; ++l) mma16832_e4m3(acc[l][2 * PAIRS], af[l], b);
            }
        }
        cp_wait<NSA - 2>();
        __syncthreads();
    }
}

template <int MATS, int XM, int K2, int MTL, int NG, int KS, int NSA, int NGR, bool BF16_OUT, typename SideFn>
__device__ __forceinline__ void gm3_fp8_item(const Args& a, const float* __restrict__ s0,
                                             const float* __restrict__ s1, unsigned char* smem, const int* rows_sh,
                                             int e, int cnt, int nb, SideFn&& side) {
    using C = CfgFp8<MATS, XM, K2, MTL, NG, KS, NSA, NGR>;
    constexpr int THREADS = C::THREADS, BM = C::BM, LDA = C::LDA, LDE = C::LDE, ER = C::ER, CPR = C::CPR,
                  TW = C::TW, W = C::W;
    constexpr int ACH = XM * BM * CPR, WCH = MATS * KS * NB * K2;
    constexpr int APT = (ACH + THREADS - 1) / THREADS, WPT = (WCH + THREADS - 1) / THREADS;
    float* ep = reinterpret_cast<float*>(smem);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int mat = warp / C::WPM, slice = warp % C::WPM;
    const int xmat = XM == 1 ? 0 : mat;
    const int g = lane >> 2, t = lane & 3;
    const int K = a.K, N = a.N, KT = K >> 4, NTILES = N >> 4, S = KT / KS;
    const size_t se = (size_t)KT * NTILES * TW;
    const int lr = (lane & 7) + ((lane >> 4) << 3), lc = (lane >> 3) & 1;
    const LaneMap<K2> map(lane);
    const uint8_t* x0 = reinterpret_cast<const uint8_t*>(a.x0);
    const uint8_t* x1 = reinterpret_cast<const uint8_t*>(a.x1);
    const uint32_t* te0 = a.tp0 ? reinterpret_cast<const uint32_t*>(a.tp0[e]) : a.t0 + (size_t)e * se;
    const uint32_t* te1 = a.tp1 ? reinterpret_cast<const uint32_t*>(a.tp1[e]) : a.t1 + (size_t)e * se;
    const int cnt16 = (cnt + 15) & ~15;

    auto load_stage = [&](int s) {
        unsigned char* st = smem + (size_t)(s % NSA) * C::STAGE;
        uint8_t* ra = reinterpret_cast<uint8_t*>(st);
        uint32_t* rw = reinterpret_cast<uint32_t*>(st + C::A_BYTES);
        const int k0 = s * KS * 16;
#pragma unroll
        for (int j = 0; j < APT; ++j) {
            const int i = threadIdx.x + j * THREADS;
            const int m = i / (BM * CPR), r = (i / CPR) % BM, c = i % CPR;
            if ((ACH % THREADS == 0 || i < ACH) && r < cnt16) {
                const int row = rows_sh[r];
                const bool ok = row >= 0;
                cp_async16(ra + ((size_t)m * BM + r) * LDA + swz<CPR>(r, c) * 16,
                           (m ? x1 : x0) + (ok ? (size_t)row * K + k0 + c * 16 : 0), ok);
            }
        }
        const size_t ws = (size_t)s * KS * NTILES * TW;
#pragma unroll
        for (int j = 0; j < WPT; ++j) {
            const int i = threadIdx.x + j * THREADS;
            if (WCH % THREADS == 0 || i < WCH) {
                const int q = i % K2, n = (i / K2) % NB, kk = (i / (K2 * NB)) % KS, m = i / (K2 * NB * KS);
                const size_t src_off = ws + (size_t)(kk * NTILES + nb * NB + n) * TW + q * 4;
                cp_async16(rw + ((m * KS + kk) * NB + n) * TW + q * 4, (m ? te1 : te0) + src_off, true);
            }
        }
    };

    float acc[MTL][NG][4];
#pragma unroll
    for (int l = 0; l < MTL; ++l)
#pragma unroll
        for (int n = 0; n < NG; ++n)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[l][n][c] = 0.f;

    const int n8 = (cnt + 7) >> 3;
#define GM3_FP8_K(G)                                                                                                 \
    kloop3_fp8<G, MATS, XM, K2, MTL, NG, KS, NSA, NGR>(acc, smem, S, xmat, mat, slice, lr, lc, map, load_stage, side)
    if (n8 <= 2) { GM3_FP8_K(2); }
    else if (n8 <= 4) { GM3_FP8_K(4); }
    else if (n8 <= 8) { GM3_FP8_K(8); }
    else { if constexpr (NG >= 16) GM3_FP8_K(16); else GM3_FP8_K(8); }
#undef GM3_FP8_K

#pragma unroll
    for (int rd = 0; rd < C::ROUNDS; ++rd) {
        if (rd) __syncthreads();
        if (ER * rd < cnt) {
#pragma unroll
            for (int n = 0; n < NGR; ++n) {
                const int ng = rd * NGR + n;
                float* E = ep + ((size_t)mat * ER + 8 * n + 2 * t) * LDE + slice * 16 * MTL + g;
#pragma unroll
                for (int l = 0; l < MTL; ++l) {
                    E[l * 16] = acc[l][ng][0];
                    E[LDE + l * 16] = acc[l][ng][1];
                    E[l * 16 + 8] = acc[l][ng][2];
                    E[LDE + l * 16 + 8] = acc[l][ng][3];
                }
            }
        }
        __syncthreads();
        for (int r = warp; r < ER && ER * rd + r < cnt; r += W) {
            const int row = rows_sh[ER * rd + r];
            const int c0 = 4 * lane;
            const size_t col = (size_t)e * N + nb * 128 + c0;
            const float hsc0 = HAD * s0[row];
            float v[4];
            *reinterpret_cast<float4*>(v) = *reinterpret_cast<const float4*>(ep + (size_t)r * LDE + c0);
            tf_exl3::fwht128(v, lane);
            if constexpr (MATS == 2) {
                const float hsc1 = HAD * (XM == 1 ? s0[row] : s1[row]);
                float u[4];
                *reinterpret_cast<float4*>(u) = *reinterpret_cast<const float4*>(ep + ((size_t)ER + r) * LDE + c0);
                tf_exl3::fwht128(u, lane);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float gg = fminf(v[j] * hsc0 * __half2float(a.sv0[col + j]), a.limit);
                    const float uu = fminf(fmaxf(u[j] * hsc1 * __half2float(a.sv1[col + j]), -a.limit), a.limit);
                    const float act = gg / (1.f + expf(-gg)) * uu;
                    v[j] = act * __half2float(a.sd[col + j]);
                }
                tf_exl3::fwht128(v, lane);
                half2* o = reinterpret_cast<half2*>(a.xd + (size_t)row * N + nb * 128 + c0);
                o[0] = __halves2half2(__float2half_rn(v[0] * HAD), __float2half_rn(v[1] * HAD));
                o[1] = __halves2half2(__float2half_rn(v[2] * HAD), __float2half_rn(v[3] * HAD));
            } else if constexpr (BF16_OUT) {
                __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(
                    reinterpret_cast<__nv_bfloat16*>(a.y) + (size_t)row * N + nb * 128 + c0);
                o[0] = __floats2bfloat162_rn(v[0] * hsc0 * __half2float(a.sv0[col + 0]),
                                             v[1] * hsc0 * __half2float(a.sv0[col + 1]));
                o[1] = __floats2bfloat162_rn(v[2] * hsc0 * __half2float(a.sv0[col + 2]),
                                             v[3] * hsc0 * __half2float(a.sv0[col + 3]));
            } else {
                float4 o;
                o.x = v[0] * hsc0 * __half2float(a.sv0[col + 0]);
                o.y = v[1] * hsc0 * __half2float(a.sv0[col + 1]);
                o.z = v[2] * hsc0 * __half2float(a.sv0[col + 2]);
                o.w = v[3] * hsc0 * __half2float(a.sv0[col + 3]);
                *reinterpret_cast<float4*>(a.y + (size_t)row * N + nb * 128 + c0) = o;
            }
        }
    }
}

template <int MATS, int XM, int MTL, int NG, int KS, int NSA, int NGR, bool BF16_OUT = false>
__device__ __forceinline__ void gm2_fp8_body(const Args a, const float* __restrict__ s0,
                                             const float* __restrict__ s1) {
    constexpr int BM = NG * 8, THREADS = Smem2Fp8<MATS, XM, MTL, NG, KS, NSA, NGR>::THREADS;
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ int rows_sh[BM];
    __shared__ int item_sh;
    const int NBLK = a.N >> 7, total = a.npass[0] * NBLK;
    int next = blockIdx.x;
    auto noop = [](int) {};
    for (;;) {
        __syncthreads();
        if (threadIdx.x == 0) item_sh = a.ticket ? atomicAdd(a.ticket, 1) : next;
        next += gridDim.x;
        __syncthreads();
        const int item = item_sh;
        if (item >= total) break;
        const int tt = item / NBLK, nb = item % NBLK;
        const int e = a.pe[tt], off = a.poff[tt], cnt = a.pcnt[tt];
        for (int i = threadIdx.x; i < BM; i += THREADS) rows_sh[i] = i < cnt ? a.order[off + i] : -1;
        __syncthreads();
        switch (a.k2e[e]) {
#define GM2_FP8_CASE(K)                                                                                               \
    case K:                                                                                                           \
        gm3_fp8_item<MATS, XM, K, MTL, NG, KS, Ring2Fp8<MATS, XM, K, MTL, NG, KS, NSA, NGR>::value, NGR, BF16_OUT>(  \
            a, s0, s1, smem, rows_sh, e, cnt, nb, noop);                                                              \
        break;
            GM2_WIDTHS(GM2_FP8_CASE)
#undef GM2_FP8_CASE
            default: break;
        }
    }
}

__device__ __forceinline__ const uint32_t* ld_relaxed_ptr(const int64_t* p) {
    uint64_t v;
    asm volatile("ld.global.relaxed.gpu.b64 %0, [%1];\n" : "=l"(v) : "l"(p));
    return reinterpret_cast<const uint32_t*>(v);
}

// Asks for `bytes` (a multiple of 16) at `p` (16-byte aligned) in L2. Nothing waits for it, nothing is written: no bit can change.
__device__ __forceinline__ void l2_ahead(const void* p, uint32_t bytes) {
#if __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
#endif
}

// AHD > 0: the weights of the stage AHD past the last one loaded are asked into L2, across the item's end into the next item's
// first stages (x3gm3.cu's gm3a_kernel, TF_DSV41_GM_AHEAD, for this unit's stages of KS 4).
template <int MATS, int XM, int MTL, int NG, int KS, int NSA, int NGR, bool BF16_OUT = false, int AHD = 0>
__device__ __forceinline__ void gm3_fp8_body(const Args a, const float* __restrict__ s0,
                                             const float* __restrict__ s1) {
    constexpr int BM = NG * 8, THREADS = Smem2Fp8<MATS, XM, MTL, NG, KS, NSA, NGR>::THREADS, AHEAD = 5;
    constexpr int RPT = (BM + THREADS - 1) / THREADS;
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ int rows_sh[2][BM];
    __shared__ int meta_sh[2][4];
    const int NBLK = a.N >> 7, total = a.npass[0] * NBLK;
    int next = blockIdx.x;
    if (threadIdx.x == 0) {
        const int item = a.ticket ? atomicAdd(a.ticket, 1) : next;
        meta_sh[0][0] = item;
        if (item < total) {
            const int tt = item / NBLK;
            meta_sh[0][1] = a.pe[tt];
            meta_sh[0][2] = a.poff[tt];
            meta_sh[0][3] = a.pcnt[tt];
        }
    }
    next += gridDim.x;
    __syncthreads();
    if (meta_sh[0][0] < total)
        for (int i = threadIdx.x; i < BM; i += THREADS) rows_sh[0][i] = i < meta_sh[0][3] ? a.order[meta_sh[0][2] + i] : -1;
    int cur = 0;
    // AHD: warp w's lane 0 owns chunk w of a stage, the NB tiles of one 16-row of one matrix: contiguous in the weights
    constexpr int CHUNKS = MATS * KS, LAST = NSA - 1 + AHD;
    static_assert(AHD == 0 || CHUNKS * 32 <= THREADS, "a warp a chunk");
    const bool owner = AHD > 0 && (threadIdx.x & 31) == 0 && (threadIdx.x >> 5) < CHUNKS;
    const int cm = (threadIdx.x >> 5) / KS, ck = (threadIdx.x >> 5) % KS, NT = a.N >> 4, ST = (a.K >> 4) / KS;
    auto weights = [&](int e, int k2, const uint32_t* te, int nb) {   // chunk's first word at stage 0
        const uint32_t* w = te ? te : (cm ? a.t1 : a.t0) + (size_t)e * ((size_t)(a.K >> 4) * NT * 4 * k2);
        return w + (size_t)(ck * NT + nb * NB) * 4 * k2;
    };
    bool cold = true;                                           // the first item: nobody asked for its stages
    for (;;) {
        __syncthreads();
        const int item = meta_sh[cur][0];
        if (item >= total) break;
        const int nb = item % NBLK, e = meta_sh[cur][1], cnt = meta_sh[cur][3];
        const int nx = cur ^ 1;
        int claim = 0, pe_v = 0, off_v = 0, cnt_v = 0, rows_v[RPT];
        const uint32_t *w_now = nullptr, *w_next = nullptr;
        int k_now = 0, k_next = 0;                              // 0: no next item
        if (owner) {
            const int64_t* tp = cm ? a.tp1 : a.tp0;
            k_now = a.k2e[e];
            w_now = weights(e, k_now, tp ? reinterpret_cast<const uint32_t*>(tp[e]) : nullptr, nb);
            if (cold)
                for (int j = NSA - 1; j < LAST && j < ST; ++j) l2_ahead(w_now + (size_t)j * KS * NT * 4 * k_now, NB * 16 * k_now);
        }
        cold = false;
        auto ahead = [&](int s) {
            if (!owner) return;
            if (s == 4) {                                       // published at stage 2
                if (meta_sh[nx][0] < total) {
                    const int64_t* tp = cm ? a.tp1 : a.tp0;
                    const int en = meta_sh[nx][1];
                    k_next = ld_relaxed(a.k2e + en);
                    w_next = tp ? ld_relaxed_ptr(tp + en) : nullptr;
                }
            } else if (s == 5 && k_next) {
                w_next = weights(meta_sh[nx][1], k_next, w_next, meta_sh[nx][0] % NBLK);
            }
            const int j = s + LAST;
            if (j < ST) l2_ahead(w_now + (size_t)j * KS * NT * 4 * k_now, NB * 16 * k_now);
            else if (s >= 5 && k_next && j - ST < ST) l2_ahead(w_next + (size_t)(j - ST) * KS * NT * 4 * k_next, NB * 16 * k_next);
        };
        auto side = [&](int s) {
            if constexpr (AHD > 0) ahead(s);
            if (s == 0) {
                if (threadIdx.x == 0) claim = a.ticket ? atomicAdd(a.ticket, 1) : next;
                next += gridDim.x;
            } else if (s == 1) {
                if (threadIdx.x == 0 && claim < total) {
                    const int tt = claim / NBLK;
                    pe_v = ld_relaxed(a.pe + tt);
                    off_v = ld_relaxed(a.poff + tt);
                    cnt_v = ld_relaxed(a.pcnt + tt);
                }
            } else if (s == 2) {
                if (threadIdx.x == 0) {
                    meta_sh[nx][0] = claim;
                    meta_sh[nx][1] = pe_v;
                    meta_sh[nx][2] = off_v;
                    meta_sh[nx][3] = cnt_v;
                }
            } else if (s == 3) {
                const bool live = meta_sh[nx][0] < total;
                const int o = meta_sh[nx][2], c = meta_sh[nx][3];
#pragma unroll
                for (int j = 0; j < RPT; ++j) {
                    const int i = threadIdx.x + j * THREADS;
                    rows_v[j] = live && i < BM && i < c ? ld_relaxed(a.order + o + i) : -1;
                }
            } else if (s == 4) {
#pragma unroll
                for (int j = 0; j < RPT; ++j) {
                    const int i = threadIdx.x + j * THREADS;
                    if (i < BM) rows_sh[nx][i] = rows_v[j];
                }
            }
        };
        switch (a.k2e[e]) {
#define GM3_FP8_CASE(K)                                                                                               \
    case K:                                                                                                           \
        gm3_fp8_item<MATS, XM, K, MTL, NG, KS, Ring2Fp8<MATS, XM, K, MTL, NG, KS, NSA, NGR>::value, NGR, BF16_OUT>(  \
            a, s0, s1, smem, rows_sh[cur], e, cnt, nb, side);                                                         \
        break;
            GM2_WIDTHS(GM3_FP8_CASE)
#undef GM3_FP8_CASE
            default: break;
        }
        const int S = (a.K >> 4) / KS;
        for (int s = S; s < AHEAD; ++s) {
            side(s);
            if (s + 1 < AHEAD) __syncthreads();
        }
        cur = nx;
    }
}

// Fused routed rot_kernel + k16-permuted E4M3 quantization.
// 1 CTA per pair (256 threads = 8 warps), dynamic SMEM = K * sizeof(half).
template <typename TIN>
__device__ __forceinline__ void rot_quant_e4m3_body(const TIN* __restrict__ x, int x_stride,
                                                    const int* __restrict__ pick, const half* __restrict__ suh0,
                                                    const half* __restrict__ suh1, uint8_t* __restrict__ out0,
                                                    float* __restrict__ sc0, uint8_t* __restrict__ out1,
                                                    float* __restrict__ sc1, int K, int slots, int pairs, int mats) {
    const int p = blockIdx.x;
    if (p >= pairs) return;
    extern __shared__ __align__(16) half sm_xh[];
    __shared__ float sm_max[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nblk = K >> 7;
    const int e = pick[p];
    const TIN* xrow = x + (size_t)(p / slots) * x_stride;
    const int q = lane & 3, base = lane & ~3;

    for (int m = 0; m < mats; ++m) {
        if (m > 0) __syncthreads();
        const half* suh_base = (m ? suh1 : suh0) + (size_t)e * K;
        float amax = 0.0f;
        for (int blk = warp; blk < nblk; blk += 8) {
            const int col = blk * 128 + 4 * lane;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = to_f<TIN>(__ldg(xrow + col + j)) * __half2float(__ldg(suh_base + col + j));
            tf_exl3::fwht128(v, lane);
            const half2 h0 = __floats2half2_rn(v[0] * HAD, v[1] * HAD);
            const half2 h1 = __floats2half2_rn(v[2] * HAD, v[3] * HAD);
            uint2 hu;
            hu.x = *reinterpret_cast<const uint32_t*>(&h0);
            hu.y = *reinterpret_cast<const uint32_t*>(&h1);
            *reinterpret_cast<uint2*>(sm_xh + col) = hu;
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (lane == 0) sm_max[warp] = amax;
        __syncthreads();
        if (warp == 0) {
            float mx = (lane < 8) ? sm_max[lane] : 0.0f;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            if (lane == 0) {
                const float sc = fmaxf(mx, 1e-12f) / 448.0f;
                sm_max[0] = 1.0f / sc;
                (m ? sc1 : sc0)[p] = sc;
            }
        }
        __syncthreads();
        const float inv_s = sm_max[0];
        uint8_t* orow = (m ? out1 : out0) + (size_t)p * K;
        for (int col = threadIdx.x * 4; col < K; col += 256 * 4) {
            const uint2 raw = *reinterpret_cast<const uint2*>(sm_xh + col);
            const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
            const __nv_fp8_storage_t b0 = __nv_cvt_float_to_fp8(f0.x * inv_s, __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8_storage_t b1 = __nv_cvt_float_to_fp8(f0.y * inv_s, __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8_storage_t b2 = __nv_cvt_float_to_fp8(f1.x * inv_s, __NV_SATFINITE, __NV_E4M3);
            const __nv_fp8_storage_t b3 = __nv_cvt_float_to_fp8(f1.y * inv_s, __NV_SATFINITE, __NV_E4M3);
            const uint32_t pk = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
            const unsigned mask = __activemask();
            const uint32_t pa = __shfl_sync(mask, pk, base | (q >> 1));
            const uint32_t pb = __shfl_sync(mask, pk, base | ((q >> 1) + 2));
            *reinterpret_cast<uint32_t*>(orow + col) = (q & 1) ? __byte_perm(pa, pb, 0x7632) : __byte_perm(pa, pb, 0x5410);
        }
    }
}

// Quantize FP16 [M, K] -> k16-permuted E4M3 [M, K] + per-row FP32 scale [M] (for xd -> down2).
__device__ __forceinline__ void quant_e4m3_body(const half* __restrict__ xh, uint8_t* __restrict__ x8,
                                                float* __restrict__ xsc, int M, int K) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const half* xrow = xh + (size_t)row * K;
    uint8_t* orow = x8 + (size_t)row * K;
    float amax = 0.0f;
    for (int col = threadIdx.x * 4; col < K; col += 256 * 4) {
        const uint2 raw = *reinterpret_cast<const uint2*>(xrow + col);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? sm[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        if (lane == 0) {
            const float sc = fmaxf(m, 1e-12f) / 448.0f;
            sm[0] = 1.0f / sc;
            xsc[row] = sc;
        }
    }
    __syncthreads();
    const float inv_s = sm[0];
    const int q = lane & 3, base = lane & ~3;
    for (int col = threadIdx.x * 4; col < K; col += 256 * 4) {
        const uint2 raw = *reinterpret_cast<const uint2*>(xrow + col);
        const float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&raw.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&raw.y));
        const __nv_fp8_storage_t b0 = __nv_cvt_float_to_fp8(f0.x * inv_s, __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8_storage_t b1 = __nv_cvt_float_to_fp8(f0.y * inv_s, __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8_storage_t b2 = __nv_cvt_float_to_fp8(f1.x * inv_s, __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8_storage_t b3 = __nv_cvt_float_to_fp8(f1.y * inv_s, __NV_SATFINITE, __NV_E4M3);
        const uint32_t pk = (uint32_t)b0 | ((uint32_t)b1 << 8) | ((uint32_t)b2 << 16) | ((uint32_t)b3 << 24);
        const unsigned mask = __activemask();
        const uint32_t pa = __shfl_sync(mask, pk, base | (q >> 1));
        const uint32_t pb = __shfl_sync(mask, pk, base | ((q >> 1) + 2));
        *reinterpret_cast<uint32_t*>(orow + col) = (q & 1) ? __byte_perm(pa, pb, 0x7632) : __byte_perm(pa, pb, 0x5410);
    }
}

}  // namespace dsv41_x3gm

extern "C" {

__global__ void __launch_bounds__(256)
tf_x3gm_rot_quant_e4m3_bf16(const __nv_bfloat16* __restrict__ x, int x_stride, const int* __restrict__ pick,
                            const half* __restrict__ suh0, const half* __restrict__ suh1,
                            uint8_t* __restrict__ out0, float* __restrict__ sc0,
                            uint8_t* __restrict__ out1, float* __restrict__ sc1,
                            int K, int slots, int pairs, int mats) {
    dsv41_x3gm::rot_quant_e4m3_body<__nv_bfloat16>(x, x_stride, pick, suh0, suh1, out0, sc0, out1, sc1, K, slots, pairs, mats);
}

__global__ void __launch_bounds__(256)
tf_x3gm_rot_quant_e4m3_f16(const half* __restrict__ x, int x_stride, const int* __restrict__ pick,
                           const half* __restrict__ suh0, const half* __restrict__ suh1,
                           uint8_t* __restrict__ out0, float* __restrict__ sc0,
                           uint8_t* __restrict__ out1, float* __restrict__ sc1,
                           int K, int slots, int pairs, int mats) {
    dsv41_x3gm::rot_quant_e4m3_body<half>(x, x_stride, pick, suh0, suh1, out0, sc0, out1, sc1, K, slots, pairs, mats);
}

__global__ void __launch_bounds__(256)
tf_x3gm_quant_e4m3(const half* __restrict__ xh, uint8_t* __restrict__ x8, float* __restrict__ xsc, int M, int K) {
    dsv41_x3gm::quant_e4m3_body(xh, x8, xsc, M, K);
}

__global__ void __launch_bounds__(dsv41_x3gm::Smem2Fp8<2, 2, 1, 8, 4, 3, 4>::THREADS,
                                  dsv41_x3gm::Smem2Fp8<2, 2, 1, 8, 4, 3, 4>::MINB)
tf_x3gm_fp8_gu64_xm2(const dsv41_x3gm::Args a, const float* __restrict__ s0, const float* __restrict__ s1) {
    dsv41_x3gm::gm3_fp8_body<2, 2, 1, 8, 4, 3, 4>(a, s0, s1);
}

__global__ void __launch_bounds__(dsv41_x3gm::Smem2Fp8<2, 1, 1, 8, 4, 3, 4>::THREADS,
                                  dsv41_x3gm::Smem2Fp8<2, 1, 1, 8, 4, 3, 4>::MINB)
tf_x3gm_fp8_gu64_xm1(const dsv41_x3gm::Args a, const float* __restrict__ s0, const float* __restrict__ s1) {
    dsv41_x3gm::gm3_fp8_body<2, 1, 1, 8, 4, 3, 4>(a, s0, s1);
}

__global__ void __launch_bounds__(dsv41_x3gm::Smem2Fp8<2, 2, 1, 16, 4, 3, 4>::THREADS,
                                  dsv41_x3gm::Smem2Fp8<2, 2, 1, 16, 4, 3, 4>::MINB)
tf_x3gm_fp8_gu128_xm2(const dsv41_x3gm::Args a, const float* __restrict__ s0, const float* __restrict__ s1) {
    dsv41_x3gm::gm2_fp8_body<2, 2, 1, 16, 4, 3, 4>(a, s0, s1);
}

__global__ void __launch_bounds__(dsv41_x3gm::Smem2Fp8<1, 1, 1, 8, 4, 4, 8>::THREADS,
                                  dsv41_x3gm::Smem2Fp8<1, 1, 1, 8, 4, 4, 8>::MINB)
tf_x3gm_fp8_dn64(const dsv41_x3gm::Args a, const float* __restrict__ s0, const float* __restrict__ s1) {
    dsv41_x3gm::gm3_fp8_body<1, 1, 1, 8, 4, 4, 8>(a, s0, s1);
}

__global__ void __launch_bounds__(dsv41_x3gm::Smem2Fp8<1, 1, 1, 8, 4, 4, 8>::THREADS,
                                  dsv41_x3gm::Smem2Fp8<1, 1, 1, 8, 4, 4, 8>::MINB)
tf_x3gm_fp8_dn64_bf16(const dsv41_x3gm::Args a, const float* __restrict__ s0, const float* __restrict__ s1) {
    dsv41_x3gm::gm3_fp8_body<1, 1, 1, 8, 4, 4, 8, true>(a, s0, s1);
}

// TF_DSV41_GM_FP8_AHEAD: the entries above with their weights asked into L2 (the number: stages ahead). The same bytes.
__global__ void __launch_bounds__(dsv41_x3gm::Smem2Fp8<2, 2, 1, 8, 4, 3, 4>::THREADS,
                                  dsv41_x3gm::Smem2Fp8<2, 2, 1, 8, 4, 3, 4>::MINB)
tf_x3gm_fp8_gu64_xm2_a4(const dsv41_x3gm::Args a, const float* __restrict__ s0, const float* __restrict__ s1) {
    dsv41_x3gm::gm3_fp8_body<2, 2, 1, 8, 4, 3, 4, false, 4>(a, s0, s1);
}

__global__ void __launch_bounds__(dsv41_x3gm::Smem2Fp8<2, 2, 1, 16, 4, 3, 4>::THREADS,
                                  dsv41_x3gm::Smem2Fp8<2, 2, 1, 16, 4, 3, 4>::MINB)
tf_x3gm_fp8_gu128_xm2_a4(const dsv41_x3gm::Args a, const float* __restrict__ s0, const float* __restrict__ s1) {
    dsv41_x3gm::gm3_fp8_body<2, 2, 1, 16, 4, 3, 4, false, 4>(a, s0, s1);
}

__global__ void __launch_bounds__(dsv41_x3gm::Smem2Fp8<1, 1, 1, 8, 4, 4, 8>::THREADS,
                                  dsv41_x3gm::Smem2Fp8<1, 1, 1, 8, 4, 4, 8>::MINB)
tf_x3gm_fp8_dn64_bf16_a8(const dsv41_x3gm::Args a, const float* __restrict__ s0, const float* __restrict__ s1) {
    dsv41_x3gm::gm3_fp8_body<1, 1, 1, 8, 4, 4, 8, true, 8>(a, s0, s1);
}

// down at 128 members a pass: a well-filled expert's weights are decoded half as often. The same bytes as dn64.
__global__ void __launch_bounds__(dsv41_x3gm::Smem2Fp8<1, 1, 1, 16, 4, 4, 8>::THREADS,
                                  dsv41_x3gm::Smem2Fp8<1, 1, 1, 16, 4, 4, 8>::MINB)
tf_x3gm_fp8_dn128_bf16(const dsv41_x3gm::Args a, const float* __restrict__ s0, const float* __restrict__ s1) {
    dsv41_x3gm::gm3_fp8_body<1, 1, 1, 16, 4, 4, 8, true, 0>(a, s0, s1);
}

__global__ void __launch_bounds__(dsv41_x3gm::Smem2Fp8<1, 1, 1, 16, 4, 4, 8>::THREADS,
                                  dsv41_x3gm::Smem2Fp8<1, 1, 1, 16, 4, 4, 8>::MINB)
tf_x3gm_fp8_dn128_bf16_a8(const dsv41_x3gm::Args a, const float* __restrict__ s0, const float* __restrict__ s1) {
    dsv41_x3gm::gm3_fp8_body<1, 1, 1, 16, 4, 4, 8, true, 8>(a, s0, s1);
}

__global__ void __launch_bounds__(256)
tf_x3gm_combine_add_bf16(const __nv_bfloat16* __restrict__ y, const float* __restrict__ wts,
                         const float* __restrict__ sy, __nv_bfloat16* __restrict__ out, int D, int slots) {
    const int r = blockIdx.x;
    const int d = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (d >= D) return;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int k = 0; k < slots; ++k) {
        const float w = wts[r * slots + k];
        const uint2 raw = *reinterpret_cast<const uint2*>(y + ((size_t)r * slots + k) * D + d);
        const float2 v0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        const float2 v1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        a0 = fmaf(w, v0.x, a0);
        a1 = fmaf(w, v0.y, a1);
        a2 = fmaf(w, v1.x, a2);
        a3 = fmaf(w, v1.y, a3);
    }
    const float4 s = *reinterpret_cast<const float4*>(sy + (size_t)r * D + d);
    __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(out + (size_t)r * D + d);
    o[0] = __floats2bfloat162_rn(__fadd_rn(a0, s.x), __fadd_rn(a1, s.y));
    o[1] = __floats2bfloat162_rn(__fadd_rn(a2, s.z), __fadd_rn(a3, s.w));
}

}  // extern "C"
