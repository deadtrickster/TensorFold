// SPDX-License-Identifier: Apache-2.0
// Attention over the chosen keys and the window when a prompt is read, one block a (row, 32 heads), TF_DSV41_ATTN_PF_CUDA=1.
// The bytes of Triton's csa2/attn_pf.py _fused (32 heads a program), which it replaces.
//
// After jayleaton/deepseek-v41-tensorfold-spark patch 0082 (Copyright 2026 Jay Leaton, Apache-2.0): the block's shape, the
// asynchronous loads behind the products, the skipped empty tiles. Changed here: the operands lie in shared memory in the
// order in which Triton feeds them to the tensor cores, so the sums round as _fused's do. That order (attn_cuda.cu's klo / khi,
// four quad threads wide): of each 32 columns, step b (0, 1) of 16 takes 4 t + 2 b, + 1 and + 16 of quad thread t. "Place" below
// is a column's position in that order: place = 32 B + 16 b + 8 h + 2 t + e  <->  column 32 B + 16 h + 4 t + 2 b + e.
#pragma once

constexpr int PF_BMQ = 32;                        // heads a block
constexpr int PF_KT = 32;                         // keys a tile
constexpr int PF_NT = 256;
constexpr int PF_MAXSEL = 512;                    // chosen keys a row, at most

constexpr int PF_SM_Q = 0;                        // [32, 512] bf16 by place, swizzled 16 B chunks (then the output, by column)
constexpr int PF_SM_KVBF = PF_SM_Q + 32768;       // [32, 512] bf16 keys = values of the tile, by place, swizzled 16 B chunks
constexpr int PF_SM_KVRAW = PF_SM_KVBF + 32768;   // [32, 576] u8 the next tile's stored rows
constexpr int PF_SM_SC = PF_SM_KVRAW + 18432;     // [32, 8] u8 their scales
constexpr int PF_SM_P = PF_SM_SC + 256;           // [32, 32] bf16 softmax weights, keys by place
constexpr int PF_SM_TMAX = PF_SM_P + 2048;        // [2 wm][4 wn][16] fp32 tile maxima
constexpr int PF_SM_WSUM = PF_SM_TMAX + 512;      // [2 wm][4 wn][16] fp32 row sums
constexpr int PF_SM_PHYS = PF_SM_WSUM + 512;      // [20][32] int32 physical rows of all tiles (-1: masked)
constexpr int PF_SM_HAS = PF_SM_PHYS + 2560;      // [32] int32: the tile holds a key
constexpr int PF_SM_CS = PF_SM_HAS + 128;         // [64] fp32 cos, sin at the row's position
constexpr int PF_SMEM = PF_SM_CS + 256;           // 90,240 B (sm_121: at most 101,376 a block)
static_assert(PF_SMEM == 90240 && PF_SMEM <= 101376, "shared memory");

struct PfArgs {
    const uint16_t* q;
    const uint8_t* cv;
    const uint8_t* csc;
    long long cvs;
    long long css;
    const int* tok;
    long long ts;
    const int* cnt;
    const uint8_t* sv;
    const uint8_t* ssc;
    long long svs;
    long long sss;
    const int* lo;
    const int* pos;
    const int* pt;
    const float* sink;
    const float* cs;
    long long csst;
    uint16_t* out;
    int R;
    int H;
    int ring;
    int psh;
    int hg;
    int or_rows;
};
static_assert(sizeof(PfArgs) == 176, "PfArgs ABI");

// TF_DSV41_ATTN_PF_X8: where the output goes when it leaves rotated and in 8 bits, wo_a's four groups of 8 heads
struct PfX8 {
    uint8_t* x8;          // [4, or_rows, 4096] e4m3
    float* xsc;           // [4, or_rows] the rows' scales
    const half* suh[4];   // [4096] a group's input signs
};
static_assert(sizeof(PfX8) == 48, "PfX8 ABI");

// 16 B chunk c of a 512-wide bf16 row r. pf_swz: 8 rows in a row (0..7 of an 8-group) apart; pf_kswz: those of a key 8-group
// by number AND by place (bits 0, 2, 3 vary) apart.
__device__ __forceinline__ int pf_swz(int r, int c) { return (r * 64 + (c ^ (r & 7))) << 4; }
__device__ __forceinline__ int pf_kswz(int r, int c) {
    return (r * 64 + (c ^ ((r & 5) | ((((r >> 1) ^ (r >> 3)) & 1) << 1)))) << 4;
}
__device__ __forceinline__ int pf_swz32(int r, int c) { return (r * 4 + (c ^ ((r >> 1) & 3))) << 4; }
// pair numbers (two columns or keys each) of a 32-block: column pair of place pair p, and back
__device__ __forceinline__ int pf_col_pair(int p) { return ((p & 3) << 1) | ((p >> 3) & 1) | ((p & 4) << 1); }
__device__ __forceinline__ int pf_place_pair(int j) { return ((j & 1) << 3) | ((j >> 1) & 4) | ((j >> 1) & 3); }

__device__ __forceinline__ uint64_t pf_evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ uint4 pf_ld(const uint4* p, uint64_t pol) {
    uint4 r;
    asm volatile("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
}
__device__ __forceinline__ void pf_st(uint4* p, uint4 v, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
}

// Every tile's physical rows (-1: masked) and whether it holds a key, before the first tile: one pair of dependent loads a
// block, not one a tile. A warp takes a tile; the chosen keys' tiles first, then the window's.
template <bool COMP>
__device__ __forceinline__ void pf_resolve(const PfArgs& a, int* sm_phys, int* sm_has, int tid, int r, int qpos, int lo,
                                           int n_comp, int n_comp_tiles, int total_tiles) {
    const int k = tid & 31;
#pragma unroll 1
    for (int tile = tid >> 5; tile < total_tiles; tile += PF_NT / PF_KT) {
        int row = -1;
        if (COMP && tile < n_comp_tiles) {
            const int idx = tile * PF_KT + k;
            if (idx < n_comp) {
                const int tk = a.tok[static_cast<long long>(r) * a.ts + idx];
                if (tk >= 0) row = a.psh > 0 ? (a.pt[tk >> a.psh] << a.psh) + (tk & ((1 << a.psh) - 1)) : tk;
            }
        } else {
            const int p = qpos - (WINDOW - 1) + (tile - n_comp_tiles) * PF_KT + k;
            if (p >= lo && p >= 0) row = p & (a.ring - 1);
        }
        sm_phys[tile * PF_KT + k] = row;
        const int any = __any_sync(FULL, row >= 0) ? 1 : 0;
        if (k == 0) sm_has[tile] = any;
    }
}

template <bool COMP>
__device__ __forceinline__ void pf_issue_cp(const PfArgs& a, uint32_t sm_base, const int* sm_phys, int tid,
                                            int n_comp_tiles, int tile) {
    const bool comp = COMP && (tile < n_comp_tiles);
    const uint8_t* V = comp ? a.cv : a.sv;
    const uint8_t* S = comp ? a.csc : a.ssc;
    const long long vs = comp ? a.cvs : a.svs;
    const long long ss = comp ? a.css : a.sss;
    const int key = tid >> 3, lane8 = tid & 7;
    const int row = sm_phys[tile * PF_KT + key];
    const bool ok = row >= 0;
    const long long rr = ok ? static_cast<long long>(row) : 0;
#pragma unroll
    for (int blk = 0; blk < 9; ++blk) {
        const int off = blk * 64 + lane8 * 8;
        cp8(sm_base + PF_SM_KVRAW + key * VB + off, V + rr * vs + off, ok);
    }
    if (lane8 == 0) cp8(sm_base + PF_SM_SC + key * SB, S + rr * ss, ok);
    tf_common::cp_commit();
}

// 16 columns (unit u = 2 B + h: columns 16 u .. 16 u + 15) of a row go to places 32 B + 16 b + 8 h .., b = 0, 1.
// A thread's units: 8 i + lane8; b runs the other way in lanes 4 .. 7, so a step's 8 chunks lie in 8 banks.
__device__ __forceinline__ int pf_chunk(int u, int b) { return ((u & ~1) << 1) + (u & 1) + 2 * b; }

__device__ __forceinline__ uint4 pf_sel(bool c, const uint4& a, const uint4& b) {
    return make_uint4(c ? a.x : b.x, c ? a.y : b.y, c ? a.z : b.z, c ? a.w : b.w);
}

__device__ __forceinline__ void pf_dequant_tile(uint8_t* sm, int tid) {
    const int key = tid >> 3, lane8 = tid & 7;
    const uint2 sc = *reinterpret_cast<const uint2*>(sm + PF_SM_SC + key * SB);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int u = 8 * i + lane8;
        uint4 o0, o1;
        if (u < NOPE / 16) {
            const uint4 raw = *reinterpret_cast<const uint4*>(sm + PF_SM_KVRAW + key * VB + 16 * u);
            const int j = u >> 2;                                    // the 64-column scale block
            const float s = pow2b(((j < 4 ? sc.x : sc.y) >> ((j & 3) * 8)) & 0xffu);
            o0 = make_uint4(deq2(raw.x & 0xffffu, s, s), deq2(raw.y & 0xffffu, s, s), deq2(raw.z & 0xffffu, s, s),
                              deq2(raw.w & 0xffffu, s, s));
            o1 = make_uint4(deq2(raw.x >> 16, s, s), deq2(raw.y >> 16, s, s), deq2(raw.z >> 16, s, s),
                              deq2(raw.w >> 16, s, s));
        } else {
            const uint4* p = reinterpret_cast<const uint4*>(sm + PF_SM_KVRAW + key * VB + NOPE + 32 * (u - NOPE / 16));
            const uint4 x = p[0], y = p[1];
            o0 = make_uint4(x.x, x.z, y.x, y.z);
            o1 = make_uint4(x.y, x.w, y.y, y.w);
        }
        const bool up = lane8 < 4;
        const int b = up ? 0 : 1;
        *reinterpret_cast<uint4*>(sm + PF_SM_KVBF + pf_kswz(key, pf_chunk(u, b))) = pf_sel(up, o0, o1);
        *reinterpret_cast<uint4*>(sm + PF_SM_KVBF + pf_kswz(key, pf_chunk(u, b ^ 1))) = pf_sel(up, o1, o0);
    }
}

__device__ __forceinline__ void pf_butterfly(float& x, float& y) {
    const float t = __fsub_rn(x, y);
    x = __fadd_rn(x, y);
    y = t;
}

// One head's 128 columns of a quad of threads (v[j]: place pair 4 j + tq) through pfdense.cuh's pfd_rot_quant_e4m3 up to its
// fp16 value. A column's bits: 0 = e, 1 = j's bit 1, 2 and 3 = tq, 4 = j's bit 0, 5 and 6 = j's bits 2 and 3; the seven steps
// go in fwht128's order (bit 0 first), so every sum is the same sum. Returns the largest magnitude.
__device__ __forceinline__ float pf_rotate(float (&v)[16][2], half2 (&o)[16], const half* suh, int tq) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = (i & 1) | ((i & 6) << 1);
        const uint2 su = __ldg(reinterpret_cast<const uint2*>(suh + (j >> 2) * 32 + (j & 1) * 16 + tq * 4));
        const float2 sa = __half22float2(*reinterpret_cast<const half2*>(&su.x));
        const float2 sb = __half22float2(*reinterpret_cast<const half2*>(&su.y));
        v[j][0] = __fmul_rn(v[j][0], sa.x);
        v[j][1] = __fmul_rn(v[j][1], sa.y);
        v[j | 2][0] = __fmul_rn(v[j | 2][0], sb.x);
        v[j | 2][1] = __fmul_rn(v[j | 2][1], sb.y);
    }
#pragma unroll
    for (int j = 0; j < 16; ++j) pf_butterfly(v[j][0], v[j][1]);
#pragma unroll
    for (int j = 0; j < 16; ++j)
        if (!(j & 2))
            for (int e = 0; e < 2; ++e) pf_butterfly(v[j][e], v[j | 2][e]);
#pragma unroll
    for (int m = 1; m < 4; m <<= 1)
#pragma unroll
        for (int j = 0; j < 16; ++j)
            for (int e = 0; e < 2; ++e) {
                const float w = __shfl_xor_sync(FULL, v[j][e], m);
                v[j][e] = (tq & m) ? __fsub_rn(w, v[j][e]) : __fadd_rn(v[j][e], w);
            }
#pragma unroll
    for (int st = 0; st < 3; ++st) {
        const int b = st == 0 ? 1 : 2 << st;
#pragma unroll
        for (int j = 0; j < 16; ++j)
            if (!(j & b))
                for (int e = 0; e < 2; ++e) pf_butterfly(v[j][e], v[j | b][e]);
    }
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        o[j] = __floats2half2_rn(__fmul_rn(v[j][0], 0.08838834764831845f), __fmul_rn(v[j][1], 0.08838834764831845f));
        const float2 f = __half22float2(o[j]);
        m = fmaxf(m, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
    return m;
}

// The rotated head in 8 bits into shared memory: 16 B chunks, those of a group's 8 heads in 8 banks.
__device__ __forceinline__ void pf_quant(uint8_t* sm, const half2 (&o)[16], float inv, int h, int wn, int tq) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j = (i & 1) | ((i & 6) << 1);
        const float2 f = __half22float2(o[j]), g = __half22float2(o[j | 2]);
        const uint32_t b0 = __nv_cvt_float_to_fp8(__fmul_rn(f.x, inv), __NV_SATFINITE, __NV_E4M3);
        const uint32_t b1 = __nv_cvt_float_to_fp8(__fmul_rn(f.y, inv), __NV_SATFINITE, __NV_E4M3);
        const uint32_t b2 = __nv_cvt_float_to_fp8(__fmul_rn(g.x, inv), __NV_SATFINITE, __NV_E4M3);
        const uint32_t b3 = __nv_cvt_float_to_fp8(__fmul_rn(g.y, inv), __NV_SATFINITE, __NV_E4M3);
        const int c = 8 * wn + (j & 1) + (j >> 2) * 2;
        reinterpret_cast<uint32_t*>(sm + PF_SM_Q + ((h * 32 + (c ^ (h & 7))) << 4))[tq] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

// X8: jayleaton patch 0130 (wo_a's rotation in this block); here a head's rotation stays in the registers that hold its sums.
template <bool COMP, bool X8 = false>
__device__ __forceinline__ void pf_body(PfArgs a, PfX8 ox = {}) {
    extern __shared__ __align__(16) uint8_t sm[];
    const int r = blockIdx.x, hb = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3, g = lane >> 2, tq = lane & 3;
    const uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    const uint64_t pol = pf_evict_first();

    const int qpos = a.pos[0] + r;
    const int lo = max(a.lo[r], qpos - (WINDOW - 1));
    const int n_comp = COMP ? min(max(a.cnt[r], 0), PF_MAXSEL) : 0;
    const int n_comp_tiles = COMP ? ((n_comp + PF_KT - 1) >> 5) : 0;
    const int total_tiles = n_comp_tiles + (WINDOW / PF_KT);

    float* sm_tmax = reinterpret_cast<float*>(sm + PF_SM_TMAX);
    float* sm_wsum = reinterpret_cast<float*>(sm + PF_SM_WSUM);
    int* sm_phys = reinterpret_cast<int*>(sm + PF_SM_PHYS);
    int* sm_has = reinterpret_cast<int*>(sm + PF_SM_HAS);
    float* sm_cs = reinterpret_cast<float*>(sm + PF_SM_CS);
    const float NINF = -INFINITY;
    float rot0[X8 ? 16 : 1][2], rot1[X8 ? 16 : 1][2];                 // X8: this thread's two heads, rounded to bf16

    {
        const int hl = tid >> 3, lane8 = tid & 7;
        const uint4* q4 = reinterpret_cast<const uint4*>(a.q + (static_cast<long long>(r) * a.H + hb * PF_BMQ + hl) * D);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int u = 8 * i + lane8, b = lane8 >> 2;
            const uint4 x = pf_ld(q4 + 2 * u, pol), y = pf_ld(q4 + 2 * u + 1, pol);
            const uint4 o0 = make_uint4(x.x, x.z, y.x, y.z), o1 = make_uint4(x.y, x.w, y.y, y.w);
            *reinterpret_cast<uint4*>(sm + PF_SM_Q + pf_swz(hl, pf_chunk(u, b))) = pf_sel(b == 0, o0, o1);
            *reinterpret_cast<uint4*>(sm + PF_SM_Q + pf_swz(hl, pf_chunk(u, b ^ 1))) = pf_sel(b == 0, o1, o0);
        }
    }
    if (tid < 64) sm_cs[tid] = a.cs[static_cast<long long>(qpos) * a.csst + tid];
    pf_resolve<COMP>(a, sm_phys, sm_has, tid, r, qpos, lo, n_comp, n_comp_tiles, total_tiles);
    __syncthreads();

    if (sm_has[0]) {
        pf_issue_cp<COMP>(a, sm_base, sm_phys, tid, n_comp_tiles, 0);
        tf_common::cp_wait<0>();
        __syncthreads();
        pf_dequant_tile(sm, tid);
    }
    __syncthreads();

    float acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j)
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;

    const int qr = 16 * wm + (lane & 15);
    const int kr = 8 * wn + (lane & 7);
    const int half = (lane >> 3) & 1, q_sub = lane >> 4;
    const int vkey = 16 * half + 4 * ((lane & 7) >> 1) + (lane & 1);   // the key at place 8 half + (lane & 7) of step 0

    const int h0 = 16 * wm + g, h1 = h0 + 8;                          // this thread's two heads: maximum and sum so far
    float om0 = NINF, om1 = NINF, l0 = 0.0f, l1 = 0.0f;
    for (int tile = 0; tile < total_tiles; ++tile) {
        const bool fetch_nxt = tile + 1 < total_tiles && sm_has[tile + 1] != 0;
        if (fetch_nxt) pf_issue_cp<COMP>(a, sm_base, sm_phys, tid, n_comp_tiles, tile + 1);

        if (sm_has[tile]) {
            float sv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t qa[4], kb[2];
#pragma unroll 4
            for (int s = 0; s < 32; ++s) {
                qmm_frag::ldmatrix4(qa, sm_base + PF_SM_Q + pf_swz(qr, 2 * s + q_sub));
                qmm_frag::ldmatrix2(kb, sm_base + PF_SM_KVBF + pf_kswz(kr, 2 * s + half));
                qmm_frag::mma(sv, qa, kb[0], kb[1]);
            }
            const int kc = 8 * wn + 2 * tq;
            const bool v0 = sm_phys[tile * PF_KT + kc] >= 0;
            const bool v1 = sm_phys[tile * PF_KT + kc + 1] >= 0;
            const float sc = __int_as_float(0x3D3504F3);
            sv[0] = v0 ? __fmul_rn(sv[0], sc) : NINF;
            sv[1] = v1 ? __fmul_rn(sv[1], sc) : NINF;
            sv[2] = v0 ? __fmul_rn(sv[2], sc) : NINF;
            sv[3] = v1 ? __fmul_rn(sv[3], sc) : NINF;
            float m0 = fmaxf(sv[0], sv[1]), m1 = fmaxf(sv[2], sv[3]);
            m0 = fmaxf(m0, __shfl_xor_sync(FULL, m0, 2));
            m1 = fmaxf(m1, __shfl_xor_sync(FULL, m1, 2));
            m0 = fmaxf(m0, __shfl_xor_sync(FULL, m0, 1));
            m1 = fmaxf(m1, __shfl_xor_sync(FULL, m1, 1));
            if (tq == 0) {
                sm_tmax[warp * 16 + g] = m0;
                sm_tmax[warp * 16 + g + 8] = m1;
            }
            __syncthreads();

            // the tile's maximum over the four key warps, the running maximum and its factor: each thread for its two heads
            const float* tm4 = sm_tmax + wm * 64 + g;
            const float t0 = fmaxf(fmaxf(tm4[0], tm4[16]), fmaxf(tm4[32], tm4[48]));
            const float t1 = fmaxf(fmaxf(tm4[8], tm4[24]), fmaxf(tm4[40], tm4[56]));
            const bool act0 = t0 != NINF, act1 = t1 != NINF;
            const float nm0 = act0 ? fmaxf(om0, t0) : om0, nm1 = act1 ? fmaxf(om1, t1) : om1;
            const float al0 = act0 ? (om0 == NINF ? 0.0f : texp(__fsub_rn(om0, nm0))) : 1.0f;
            const float al1 = act1 ? (om1 == NINF ? 0.0f : texp(__fsub_rn(om1, nm1))) : 1.0f;
            om0 = nm0;
            om1 = nm1;
            const float p0 = (v0 && act0) ? texp(__fsub_rn(sv[0], nm0)) : 0.0f;
            const float p1 = (v1 && act0) ? texp(__fsub_rn(sv[1], nm0)) : 0.0f;
            const float p2 = (v0 && act1) ? texp(__fsub_rn(sv[2], nm1)) : 0.0f;
            const float p3 = (v1 && act1) ? texp(__fsub_rn(sv[3], nm1)) : 0.0f;
            float a0 = __fadd_rn(p0, p1), a1 = __fadd_rn(p2, p3);          // Triton's order: quad threads 2 apart, then 1,
            a0 = __fadd_rn(a0, __shfl_xor_sync(FULL, a0, 2));              // then the key warps 2 apart, then 1
            a1 = __fadd_rn(a1, __shfl_xor_sync(FULL, a1, 2));
            a0 = __fadd_rn(a0, __shfl_xor_sync(FULL, a0, 1));
            a1 = __fadd_rn(a1, __shfl_xor_sync(FULL, a1, 1));
            if (tq == 0) {
                sm_wsum[warp * 16 + g] = a0;
                sm_wsum[warp * 16 + g + 8] = a1;
            }
            const __nv_bfloat162 lo2 = __floats2bfloat162_rn(p0, p1);
            const __nv_bfloat162 hi2 = __floats2bfloat162_rn(p2, p3);
            const int pp = pf_place_pair(kc >> 1);
            reinterpret_cast<uint32_t*>(sm + PF_SM_P + pf_swz32(h0, pp >> 2))[pp & 3] = *reinterpret_cast<const uint32_t*>(&lo2);
            reinterpret_cast<uint32_t*>(sm + PF_SM_P + pf_swz32(h1, pp >> 2))[pp & 3] = *reinterpret_cast<const uint32_t*>(&hi2);
            __syncthreads();

            const float* w4 = sm_wsum + wm * 64 + g;
            l0 = __fmaf_rn(l0, al0, __fadd_rn(__fadd_rn(w4[0], w4[32]), __fadd_rn(w4[16], w4[48])));
            l1 = __fmaf_rn(l1, al1, __fadd_rn(__fadd_rn(w4[8], w4[40]), __fadd_rn(w4[24], w4[56])));
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                acc[j][0] = __fmul_rn(acc[j][0], al0);
                acc[j][1] = __fmul_rn(acc[j][1], al0);
                acc[j][2] = __fmul_rn(acc[j][2], al1);
                acc[j][3] = __fmul_rn(acc[j][3], al1);
            }
            uint32_t pa[4], vb[4];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                qmm_frag::ldmatrix4(pa, sm_base + PF_SM_P + pf_swz32(qr, 2 * b + q_sub));
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    qmm_frag::ldmatrix4t(vb, sm_base + PF_SM_KVBF + pf_kswz(vkey + 2 * b, wn * 16 + jj * 2 + q_sub));
                    qmm_frag::mma(acc[2 * jj], pa, vb[0], vb[1]);
                    qmm_frag::mma(acc[2 * jj + 1], pa, vb[2], vb[3]);
                }
            }
        } else {
            // _fused adds this tile's zeros: only -0 becomes +0
#pragma unroll
            for (int j = 0; j < 16; ++j)
                for (int e = 0; e < 4; ++e) acc[j][e] = __fadd_rn(acc[j][e], 0.0f);
        }

        if (fetch_nxt) tf_common::cp_wait<0>();
        __syncthreads();
        if (fetch_nxt) {
            pf_dequant_tile(sm, tid);
            __syncthreads();
        }
    }

    {
        auto finish = [&](float m, float l, float sink, float& af, float& den) {
            const float top = fmaxf(m, sink);
            af = (m == NINF) ? 0.0f : texp(__fsub_rn(m, top));
            den = __fmaf_rn(l, af, (sink == NINF) ? 0.0f : texp(__fsub_rn(sink, top)));
        };
        float af0, den0, af1, den1;
        finish(om0, l0, a.sink[hb * PF_BMQ + h0], af0, den0);
        finish(om1, l1, a.sink[hb * PF_BMQ + h1], af1, den1);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int p = 4 * j + tq;                                     // place pair of this warp's 128 columns
            const int cp = 64 * wn + (p & ~15) + pf_col_pair(p & 15);     // its column pair
            float x0 = div_full(__fmul_rn(acc[j][0], af0), den0);
            float x1 = div_full(__fmul_rn(acc[j][1], af0), den0);
            float y0 = div_full(__fmul_rn(acc[j][2], af1), den1);
            float y1 = div_full(__fmul_rn(acc[j][3], af1), den1);
            float c = 1.0f, s = 0.0f;
            if (cp >= NOPE / 2) {
                c = sm_cs[cp - NOPE / 2];
                s = sm_cs[32 + cp - NOPE / 2];
            }
            const float nx0 = __fmaf_rn(x0, c, __fmul_rn(x1, s)), nx1 = __fmaf_rn(x1, c, -__fmul_rn(x0, s));
            const float ny0 = __fmaf_rn(y0, c, __fmul_rn(y1, s)), ny1 = __fmaf_rn(y1, c, -__fmul_rn(y0, s));
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(nx0, nx1);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(ny0, ny1);
            if constexpr (X8) {
                const float2 f0 = __bfloat1622float2(b0), f1 = __bfloat1622float2(b1);
                rot0[j][0] = f0.x;
                rot0[j][1] = f0.y;
                rot1[j][0] = f1.x;
                rot1[j][1] = f1.y;
            } else {
                reinterpret_cast<uint32_t*>(sm + PF_SM_Q + pf_swz(h0, cp >> 2))[cp & 3] = *reinterpret_cast<const uint32_t*>(&b0);
                reinterpret_cast<uint32_t*>(sm + PF_SM_Q + pf_swz(h1, cp >> 2))[cp & 3] = *reinterpret_cast<const uint32_t*>(&b1);
            }
        }
    }
    if constexpr (X8) {
        const int g0 = 2 * wm, g1 = g0 + 1;                               // heads h0 and h1 are number g of these two groups
        half2 o0[16], o1[16];
        float m0 = pf_rotate(rot0, o0, (wm ? ox.suh[2] : ox.suh[0]) + g * D + wn * 128, tq);
        float m1 = pf_rotate(rot1, o1, (wm ? ox.suh[3] : ox.suh[1]) + g * D + wn * 128, tq);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m0 = fmaxf(m0, __shfl_xor_sync(FULL, m0, off));
            m1 = fmaxf(m1, __shfl_xor_sync(FULL, m1, off));
        }
        if (lane == 0) {
            sm_tmax[g0 * 4 + wn] = m0;
            sm_tmax[g1 * 4 + wn] = m1;
        }
        __syncthreads();
        const float* t0 = sm_tmax + g0 * 4;
        const float* t1 = sm_tmax + g1 * 4;
        const float s0 = __fdiv_rn(fmaxf(fmaxf(fmaxf(t0[0], t0[1]), fmaxf(t0[2], t0[3])), 1e-12f), 448.0f);
        const float s1 = __fdiv_rn(fmaxf(fmaxf(fmaxf(t1[0], t1[1]), fmaxf(t1[2], t1[3])), 1e-12f), 448.0f);
        if (lane == 0 && wn == 0) {
            ox.xsc[static_cast<long long>(g0) * a.or_rows + r] = s0;
            ox.xsc[static_cast<long long>(g1) * a.or_rows + r] = s1;
        }
        pf_quant(sm, o0, __frcp_rn(s0), h0, wn, tq);
        pf_quant(sm, o1, __frcp_rn(s1), h1, wn, tq);
        __syncthreads();
        const int hl = tid >> 3, lane8 = tid & 7;
        uint4* out4 = reinterpret_cast<uint4*>(ox.x8 + (static_cast<long long>(hl >> 3) * a.or_rows + r) * (8 * D) + (hl & 7) * D);
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const int c = blk * 8 + lane8;
            const uint4 w = *reinterpret_cast<const uint4*>(sm + PF_SM_Q + ((hl * 32 + (c ^ (hl & 7))) << 4));
            // the byte pairs of 16 columns as the multiply's 8-bit tensor cores take them (pfd_rot_quant_e4m3's last step)
            pf_st(out4 + c, make_uint4(__byte_perm(w.x, w.z, 0x5410), __byte_perm(w.x, w.z, 0x7632), __byte_perm(w.y, w.w, 0x5410), __byte_perm(w.y, w.w, 0x7632)), pol);
        }
        return;
    }
    __syncthreads();
    {
        const int hl = tid >> 3, lane8 = tid & 7, h = hb * PF_BMQ + hl;
        const long long dst = a.hg > 0 ? (static_cast<long long>(h / a.hg) * a.or_rows + r) * a.hg + (h % a.hg)
                                       : static_cast<long long>(r) * a.H + h;
        uint4* out4 = reinterpret_cast<uint4*>(a.out + dst * D);
#pragma unroll
        for (int blk = 0; blk < 8; ++blk) {
            const int c = blk * 8 + lane8;
            pf_st(out4 + c, *reinterpret_cast<const uint4*>(sm + PF_SM_Q + pf_swz(hl, c)), pol);
        }
    }
}
