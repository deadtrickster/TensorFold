// TF_DSV41_ENGRAM_X8: engram.wkv in 8 bits with every weight unchanged, for decode windows of 1-16 rows.
//
// The release stores these two matrices as FP8 with a power-of-two scale; the checkpoint's 16-bit values are those
// numbers written out, so each 32 x 32 block is E4M3 codes times one 2^s, exactly. tf_dsv41_engram_x8_pack finds s, writes the
// codes and counts every value that does not come back bit for bit (the loader refuses the boot if one does not).
// tf_dsv41_engram_x8 decodes to BF16 and walks K in chains of m16n8k16 steps from k = 0 up, as the BF16 GEMM it stands
// in for does: one chain where cuBLASLt does not split K at this row count, else its parts, each added to what is stored.
//
// Layout: codes [N / 16][K / 32][32 lanes][16 bytes], fac [N / 32][K / 32] fp32 = 2^(120 + s). A lane's 16 bytes are
// its B fragments of two k steps for the output columns j = lane / 4 and j + 8: k = 2q, 2q+1, 2q+8, 2q+9 (q = lane % 4).
#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

namespace dsv41_x8 {

constexpr int NC = 16;    // output columns a warp
constexpr int WK = 4;     // warps a CTA

struct PackArgs {
    const uint16_t* src;  // bf16 [N, K]
    uint8_t* codes;
    float* fac;
    int* bad;             // values that did not come back
    int N, K;
};

struct LinearArgs {
    const uint8_t* codes;
    const float* fac;
    const uint16_t* x; long long xs;   // bf16 [M, K], row stride xs
    uint16_t* y; long long ys;         // bf16 [M, N], row stride ys
    int M, N, K;
    int SK;               // parts of K an output's sum is cut into, added in order: the GEMM's own choice at this M
    int rnd;              // 1: the sum so far is stored as bf16 before the next part joins it (its reduction scheme 1)
};

// code (sign 1, exponent 4, mantissa 3) -> the fp32 with those fields, times fac: exact, subnormals and -0 included
__device__ __forceinline__ float decode(uint32_t word, int byte, float fac) {
    const int hi = static_cast<int>(word << (24 - 8 * byte));
    return __fmul_rn(__uint_as_float(static_cast<uint32_t>(hi >> 4) & 0x87f00000u), fac);
}
__device__ __forceinline__ uint32_t pair_bf16(float a, float b) {   // both have at most 4 significant bits: exact
    return (__float_as_uint(a) >> 16) | (__float_as_uint(b) & 0xffff0000u);
}

// one 32 x 32 block a CTA; thread t holds values 4 t .. 4 t + 3 of it
extern "C" __global__ void __launch_bounds__(256) tf_dsv41_engram_x8_pack(const PackArgs a) {
    __shared__ int red[2][256];
    __shared__ uint8_t out[1024];
    const int nb = blockIdx.y, kb = blockIdx.x, t = threadIdx.x;
    uint16_t v[4];
    int top = -1000, low = 1000;      // the block's top exponent; its lowest set bit's
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = 4 * t + i, r = e >> 5, c = e & 31;
        v[i] = a.src[static_cast<long long>(nb * 32 + r) * a.K + kb * 32 + c];
        const int ex = (v[i] >> 7) & 255, m = v[i] & 127;
        if ((v[i] & 0x7fff) == 0) continue;
        const int sig = ex ? 128 | m : m, x = (ex ? ex : 1) - 127 - 7;     // |v| = sig 2^x
        const int hb = 31 - __clz(sig), lb = __ffs(sig) - 1;
        // a mantissa of 1.875 cannot take the top field (that code is the NaN), so it asks for one more
        top = max(top, x + hb + (hb >= 3 && (sig >> (hb - 3)) == 15 ? 1 : 0));
        low = min(low, x + lb);
    }
    red[0][t] = top;
    red[1][t] = low;
    __syncthreads();
    for (int w = 128; w > 0; w >>= 1) {
        if (t < w) {
            red[0][t] = max(red[0][t], red[0][t + w]);
            red[1][t] = min(red[1][t], red[1][t + w]);
        }
        __syncthreads();
    }
    top = red[0][0];
    const bool empty = top == -1000;
    const int s = empty ? 0 : top - 8;                     // the largest value in field 15: |code| = 2^8 (1 + m / 8)
    const float fac = scalbnf(1.0f, 120 + s);
    int bad = (s < -240 || s > 7) ? 4 : 0;                 // fac must be a normal fp32
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float mag = fabsf(__uint_as_float(static_cast<uint32_t>(v[i]) << 16));
        const uint32_t f = __float_as_uint(scalbnf(mag, -(120 + s)));      // fields at bits 26..23 and 22..20
        const uint32_t code = ((v[i] >> 8) & 0x80u) | ((f >> 20) & 0x7fu);
        out[4 * t + i] = static_cast<uint8_t>(code);
        const uint32_t back = __float_as_uint(decode(code, 0, fac));
        if (back != static_cast<uint32_t>(v[i]) << 16 || (code & 0x7f) == 0x7f) ++bad;
    }
    __syncthreads();
    // byte t's place: half h (rows 0-15 / 16-31) -> its own warp's block; lane, word and byte from (row, column)
    for (int b = t; b < 1024; b += 256) {
        const int h = b >> 9, lane = (b >> 4) & 31, w = (b >> 2) & 3, c = b & 3;
        const int q = lane & 3, col = (lane >> 2) + ((w & 1) ? 8 : 0), k = ((w >> 1) ? 16 : 0) + 2 * q + (c & 1) + ((c >> 1) ? 8 : 0);
        a.codes[(static_cast<long long>(nb * 2 + h) * (a.K / 32) + kb) * 512 + (b & 511)] = out[(h * 16 + col) * 32 + k];
    }
    if (t == 0) a.fac[static_cast<long long>(nb) * (a.K / 32) + kb] = fac;
    if (bad) atomicAdd(a.bad, bad);
}

__device__ __forceinline__ uint4 ld_codes(const void* p) {     // one pass over them: past L1, first to leave L2
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    return *static_cast<const uint4*>(p);
#else
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    uint4 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
#endif
}
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t rnd_bf16(float f) {
    unsigned short h;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

extern "C" __global__ void __launch_bounds__(WK * 32, 5) tf_dsv41_engram_x8(const LinearArgs p) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, q = lane & 3;
    const int n16 = blockIdx.x * WK + warp, KB = p.K >> 5;
    const uint4* w = reinterpret_cast<const uint4*>(p.codes + static_cast<long long>(n16) * KB * 512) + lane;
    const float* fac = p.fac + static_cast<long long>(n16 >> 1) * KB;
    // rows past the window repeat its last one; their sums are not stored
    const uint32_t* x0 = reinterpret_cast<const uint32_t*>(p.x + static_cast<long long>(min(g, p.M - 1)) * p.xs) + q;
    const uint32_t* x1 = reinterpret_cast<const uint32_t*>(p.x + static_cast<long long>(min(g + 8, p.M - 1)) * p.xs) + q;
    float acc[2][4], sum[2][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i >> 2][i & 3] = sum[i >> 2][i & 3] = 0.0f;
    const int part = KB / p.SK;
    int left = part;
    bool first = true;
    uint4 cur = ld_codes(w);
    float fc = __ldg(fac);
#pragma unroll 1
    for (int kb = 0; kb < KB; ++kb) {
        uint4 nxt = cur;
        float fn = fc;
        if (kb + 1 < KB) {
            nxt = ld_codes(w + static_cast<long long>(kb + 1) * 32);
            fn = __ldg(fac + kb + 1);
        }
#pragma unroll
        for (int st = 0; st < 2; ++st) {
            const int o = kb * 16 + st * 8;                      // u32s to this step's k = 0
            const uint32_t a[4] = {x0[o], x1[o], x0[o + 4], x1[o + 4]};
            const uint32_t c0 = st ? cur.z : cur.x, c1 = st ? cur.w : cur.y;
            mma(acc[0], a, pair_bf16(decode(c0, 0, fc), decode(c0, 1, fc)), pair_bf16(decode(c0, 2, fc), decode(c0, 3, fc)));
            mma(acc[1], a, pair_bf16(decode(c1, 0, fc), decode(c1, 1, fc)), pair_bf16(decode(c1, 2, fc), decode(c1, 3, fc)));
        }
        cur = nxt;
        fc = fn;
        if (p.SK > 1 && --left == 0) {
            left = part;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float& s = sum[i >> 2][i & 3];
                s = first ? acc[i >> 2][i & 3] : __fadd_rn(acc[i >> 2][i & 3], s);
                if (p.rnd && kb + 1 < KB) s = __uint_as_float(rnd_bf16(s) << 16);
                acc[i >> 2][i & 3] = 0.0f;
            }
            first = false;
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int r = g + 8 * u;
            if (r >= p.M) continue;
            const float* v = p.SK > 1 ? sum[h] : acc[h];
            *reinterpret_cast<uint32_t*>(p.y + r * p.ys + n16 * NC + 8 * h + 2 * q) = rnd_bf16(v[2 * u]) | (rnd_bf16(v[2 * u + 1]) << 16);
        }
}

}  // namespace dsv41_x8
