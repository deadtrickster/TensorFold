// SPDX-License-Identifier: Apache-2.0
// Attention when replies are written, one block a (row, piece of 128 keys) for all 32 heads: split_kernel's bytes.
// split_kernel's P = 1 form (attn_split.cuh) runs a block a (row, piece, 16 heads) and unpacks each key from its bytes at every use.
// Here a tile of 32 keys is unpacked once into bf16 (attn_pf.cuh's way: operands by place), and the keys are loaded once for the 32 heads.
// The arithmetic is split_kernel's: a piece's running maximum, factor, sum and products over its four tiles from zero, then the merge
// of the five pieces in float32, the sink, the division, the inverse rotation.
#pragma once

constexpr int WR_SM_CS = PF_SM_CS;                // [64] fp32: the row's rotation
constexpr int WR_SM_ML = PF_SM_TMAX;              // after the products: [32] m, [32] l of this piece
constexpr int WR_SM_ABF = WR_SM_ML + 256;         // [5][32] a, [5][32] b, [32] af, [32] den
constexpr int WR_SM_PO = 0;                       // after the products: [32][512] fp32 partial sums (over q and the keys)
constexpr int WR_KP = 32 * D * 4;                 // 65,536
static_assert(WR_SM_ABF + 12 * 128 <= PF_SMEM && PF_SM_KVBF == 32768 && WR_KP <= PF_SM_KVRAW, "the merge's room");

__device__ __forceinline__ float4 wr_peer4(uint32_t at, uint32_t q) {
    uint32_t b; float4 v;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(b) : "r"(at), "r"(q));
    asm volatile("ld.shared::cluster.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(b) : "memory");
    return v;
}

// The five pieces' (m, l) of head h -> their factors, af and the denominator (merge_cols' chain).
__device__ __forceinline__ void wr_chain(const float (&pm)[NCH], const float (&pl)[NCH], float sink, float* abf, int h) {
    float m = -INFINITY, l = 0.f;
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
        const float cm = pm[c], cl = pl[c];
        const bool act = cl > 0.f;
        float aa, bb;
        if (c == 0) {
            const float nm = act ? fmaxf(cm, -INFINITY) : -INFINITY;
            bb = act ? texp(__fsub_rn(cm, nm)) : 0.f;
            aa = 0.f;
            l = __fmaf_rn(bb, cl, 0.f);
            m = nm;
        } else {
            const float nm = act ? fmaxf(m, cm) : m;
            aa = act ? (m == -INFINITY ? 0.f : texp(__fsub_rn(m, nm))) : 1.f;
            bb = act ? texp(__fsub_rn(cm, nm)) : 0.f;
            l = __fmaf_rn(l, aa, __fmul_rn(bb, cl));
            m = nm;
        }
        abf[c * 32 + h] = aa;
        abf[(NCH + c) * 32 + h] = bb;
    }
    const float top = fmaxf(m, sink);
    const float af = m == -INFINITY ? 0.f : texp(__fsub_rn(m, top));
    const float e = sink == -INFINITY ? 0.f : texp(__fsub_rn(sink, top));
    abf[2 * NCH * 32 + h] = af;
    abf[(2 * NCH + 1) * 32 + h] = __fmaf_rn(l, af, e);
}

// One warp's 128 columns of a head, four a thread: x -> the inverse rotation, then bf16 out, or wo_a's signs, FWHT and fp16
// (emit_merged_4; the signs `su` come in with the partial sums, so no store waits for a load).
__device__ __forceinline__ void wr_emit(const Args& a, const float* csr, int r, int h, int d, const float (&x)[4], uint2 su, int lane) {
    __nv_bfloat16 bv[4];
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
        const int p = (d + i) >> 1;
        const float c = p >= 224 ? csr[p - 224] : 1.f, s = p >= 224 ? csr[32 + p - 224] : 0.f;
        bv[i] = __float2bfloat16_rn(__fmaf_rn(x[i], c, __fmul_rn(x[i + 1], s)));
        bv[i + 1] = __float2bfloat16_rn(__fmaf_rn(x[i + 1], c, -__fmul_rn(x[i], s)));
    }
    if (a.woa_xh != nullptr) {
        const half2 s01 = *reinterpret_cast<const half2*>(&su.x), s23 = *reinterpret_cast<const half2*>(&su.y);
        float v[4] = {__fmul_rn(__bfloat162float(bv[0]), __low2float(s01)), __fmul_rn(__bfloat162float(bv[1]), __high2float(s01)),
                      __fmul_rn(__bfloat162float(bv[2]), __low2float(s23)), __fmul_rn(__bfloat162float(bv[3]), __high2float(s23))};
        attn_fwht128(v, lane);
        constexpr float HAD = 0.08838834764831845f;
        const half2 h01 = __halves2half2(__float2half_rn(__fmul_rn(v[0], HAD)), __float2half_rn(__fmul_rn(v[1], HAD)));
        const half2 h23 = __halves2half2(__float2half_rn(__fmul_rn(v[2], HAD)), __float2half_rn(__fmul_rn(v[3], HAD)));
        const uint2 w = make_uint2(*reinterpret_cast<const uint32_t*>(&h01), *reinterpret_cast<const uint32_t*>(&h23));
        const int hpg = a.woa_hpg, gi = h / hpg;
        *reinterpret_cast<uint2*>(a.woa_xh + ((static_cast<long long>(gi) * a.R + r) * hpg + (h - gi * hpg)) * D + d) = w;
    } else {
        const __nv_bfloat162 b0 = __halves2bfloat162(bv[0], bv[1]), b1 = __halves2bfloat162(bv[2], bv[3]);
        *reinterpret_cast<uint2*>(a.out + (static_cast<long long>(r) * 32 + h) * D + d) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    }
}
__device__ __forceinline__ uint2 wr_signs(const Args& a, int h, int d) {
    if (a.woa_xh == nullptr) return make_uint2(0u, 0u);
    const int gi = h / a.woa_hpg;
    return *reinterpret_cast<const uint2*>(a.woa_suh[gi] + static_cast<long long>(h - gi * a.woa_hpg) * D + d);
}

// The five partials of a value (a piece without keys: zero) -> its quotient (merge_cols' body).
__device__ __forceinline__ void wr_sum(const float* abf, int h, const float4 (&v)[NCH], float (&x)[4]) {
    float o[4];
#pragma unroll
    for (int c = 0; c < NCH; ++c) {
        const float co[4] = {v[c].x, v[c].y, v[c].z, v[c].w};
        const float aa = abf[c * 32 + h], bb = abf[(NCH + c) * 32 + h];
#pragma unroll
        for (int i = 0; i < 4; ++i) o[i] = c == 0 ? __fmaf_rn(bb, co[i], 0.f) : __fmaf_rn(o[i], aa, __fmul_rn(co[i], bb));
    }
    const float af = abf[2 * NCH * 32 + h], den = abf[(2 * NCH + 1) * 32 + h];
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = div_full(__fmul_rn(o[i], af), den);
}

// The four tiles of one piece: (m, l) of this thread's two heads and its share of the sums, attn_pf.cuh's loop.
__device__ __forceinline__ void wr_tiles(uint8_t* sm, const uint8_t* V, const uint8_t* S, long long vs, long long ss, int tid, float (&om)[2],
                                         float (&lo)[2], float (&acc)[16][4]) {
    const int lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3, g = lane >> 2, tq = lane & 3;
    const uint32_t sm_base = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    float* sm_tmax = reinterpret_cast<float*>(sm + PF_SM_TMAX);
    float* sm_wsum = reinterpret_cast<float*>(sm + PF_SM_WSUM);
    const int* sm_phys = reinterpret_cast<const int*>(sm + PF_SM_PHYS);
    const int* sm_has = reinterpret_cast<const int*>(sm + PF_SM_HAS);
    const float NINF = -INFINITY;
    auto fetch = [&](int tile) {
        const int key = tid >> 3, lane8 = tid & 7, row = sm_phys[tile * PF_KT + key];
        const bool ok = row >= 0;
        const long long rr = ok ? row : 0;
#pragma unroll
        for (int blk = 0; blk < 9; ++blk) cp8(sm_base + PF_SM_KVRAW + key * VB + blk * 64 + lane8 * 8, V + rr * vs + blk * 64 + lane8 * 8, ok);
        if (lane8 == 0) cp8(sm_base + PF_SM_SC + key * SB, S + rr * ss, ok);
        tf_common::cp_commit();
    };
    if (sm_has[0]) {
        fetch(0);
        tf_common::cp_wait<0>();
        __syncthreads();
        pf_dequant_tile(sm, tid);
    }
    __syncthreads();
    const int qr = 16 * wm + (lane & 15), kr = 8 * wn + (lane & 7), half = (lane >> 3) & 1, q_sub = lane >> 4;
    const int vkey = 16 * half + 4 * ((lane & 7) >> 1) + (lane & 1);
    const int h0 = 16 * wm + g, h1 = h0 + 8;
    float om0 = NINF, om1 = NINF, l0 = 0.0f, l1 = 0.0f;
    for (int tile = 0; tile < CH / PF_KT; ++tile) {
        const bool nxt = tile + 1 < CH / PF_KT && sm_has[tile + 1] != 0;
        if (nxt) fetch(tile + 1);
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
            const bool v0 = sm_phys[tile * PF_KT + kc] >= 0, v1 = sm_phys[tile * PF_KT + kc + 1] >= 0;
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
            float a0 = __fadd_rn(p0, p1), a1 = __fadd_rn(p2, p3);
            a0 = __fadd_rn(a0, __shfl_xor_sync(FULL, a0, 2));
            a1 = __fadd_rn(a1, __shfl_xor_sync(FULL, a1, 2));
            a0 = __fadd_rn(a0, __shfl_xor_sync(FULL, a0, 1));
            a1 = __fadd_rn(a1, __shfl_xor_sync(FULL, a1, 1));
            if (tq == 0) {
                sm_wsum[warp * 16 + g] = a0;
                sm_wsum[warp * 16 + g + 8] = a1;
            }
            const __nv_bfloat162 lo2 = __floats2bfloat162_rn(p0, p1), hi2 = __floats2bfloat162_rn(p2, p3);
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
#pragma unroll
            for (int j = 0; j < 16; ++j)                                  // split_kernel adds the tile's zeros: only -0 becomes +0
                for (int e = 0; e < 4; ++e) acc[j][e] = __fadd_rn(acc[j][e], 0.0f);
        }
        if (nxt) tf_common::cp_wait<0>();
        __syncthreads();
        if (nxt) {
            pf_dequant_tile(sm, tid);
            __syncthreads();
        }
    }
    om[0] = om0; om[1] = om1; lo[0] = l0; lo[1] = l1;
}

template <bool ROWS, bool CL>
__device__ __forceinline__ void wr_body(const Args& a) {
    extern __shared__ __align__(16) uint8_t sm[];
    const int r = blockIdx.z, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3, g = lane >> 2, tq = lane & 3;
    const int c = CL ? static_cast<int>(cl_rank()) : blockIdx.x;
    const int cnt = a.has_comp ? a.cnt[r] : 0;
    auto works = [&](int cc) { return cc == NCOMP || cc * CH < cnt; };   // chunk_works
    const bool mine = works(c);
    if (!CL && !mine) return;
    const int need = min(max((cnt + CH - 1) / CH, 0), NCOMP) + 1;
    const int at = row_pos<ROWS>(a, r);
    const float* csr = a.cs + static_cast<long long>(at) * a.csst;
    float* sm_cs = reinterpret_cast<float*>(sm + WR_SM_CS);
    float* ml = reinterpret_cast<float*>(sm + WR_SM_ML);
    float* abf = reinterpret_cast<float*>(sm + WR_SM_ABF);
    const float NINF = -INFINITY;
    if (tid < 64) sm_cs[tid] = csr[tid];
    float acc[16][4];
#pragma unroll
    for (int j = 0; j < 16; ++j)
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;
    float om[2] = {NINF, NINF}, ol[2] = {0.f, 0.f};
    if (mine) {
        {                                                                // q by place, its last 64 columns rotated (rope_word)
            const int hl = tid >> 3, lane8 = tid & 7;
            const uint4* q4 = reinterpret_cast<const uint4*>(a.q + (static_cast<long long>(r) * 32 + hl) * D);
            uint4 x[4], y[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { x[i] = q4[2 * (8 * i + lane8)]; y[i] = q4[2 * (8 * i + lane8) + 1]; }
            if (lane8 >= 4) {
                const int j = 8 * (lane8 - 4);
                x[3] = make_uint4(rope_word(x[3].x, csr, j), rope_word(x[3].y, csr, j + 1), rope_word(x[3].z, csr, j + 2), rope_word(x[3].w, csr, j + 3));
                y[3] = make_uint4(rope_word(y[3].x, csr, j + 4), rope_word(y[3].y, csr, j + 5), rope_word(y[3].z, csr, j + 6), rope_word(y[3].w, csr, j + 7));
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int u = 8 * i + lane8, b = lane8 >> 2;
                const uint4 o0 = make_uint4(x[i].x, x[i].z, y[i].x, y[i].z), o1 = make_uint4(x[i].y, x[i].w, y[i].y, y[i].w);
                *reinterpret_cast<uint4*>(sm + PF_SM_Q + pf_swz(hl, pf_chunk(u, b))) = pf_sel(b == 0, o0, o1);
                *reinterpret_cast<uint4*>(sm + PF_SM_Q + pf_swz(hl, pf_chunk(u, b ^ 1))) = pf_sel(b == 0, o1, o0);
            }
        }
        if (tid < CH) {                                                  // the piece's 128 rows (-1: masked), and whether a tile has one
            const long long sl = ROWS ? a.sl[r] : 0;
            int row = -1;
            if (c < NCOMP) {
                const int idx = c * CH + tid;
                if (idx < cnt) {
                    const int tk = a.tok[static_cast<long long>(r) * a.ts + idx];
                    if (tk >= 0) row = a.psh > 0 ? ((a.pt + (ROWS ? sl * a.pts : 0))[tk >> a.psh] << a.psh) + (tk & ((1 << a.psh) - 1)) : tk;
                }
            } else {
                const int lo = max(a.lo[r], at - (WINDOW - 1)), p = at - (WINDOW - 1) + tid;
                if (p >= lo && p >= 0) row = (p & (a.ring - 1)) + (ROWS ? static_cast<int>(sl) * a.ring : 0);
            }
            reinterpret_cast<int*>(sm + PF_SM_PHYS)[tid] = row;
            const int any = __any_sync(FULL, row >= 0) ? 1 : 0;
            if (lane == 0) reinterpret_cast<int*>(sm + PF_SM_HAS)[warp] = any;
        }
        __syncthreads();
        const bool comp = c < NCOMP;
        wr_tiles(sm, comp ? a.cv : a.sv, comp ? a.csc : a.ssc, comp ? a.cvs : a.svs, comp ? a.css : a.sss, tid, om, ol, acc);
    }
    const bool direct = (a.flags & 2) && !(a.has_comp && cnt > 0);       // the window alone: no partial leaves the block (row)
    const long long pb = (static_cast<long long>(c) * a.R + r) * 32;
    __syncthreads();
    if (mine) {
        const int h0 = 16 * wm + g, h1 = h0 + 8;
        float* po = (CL || direct) ? reinterpret_cast<float*>(sm + WR_SM_PO) : a.po + pb * D;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int p = 4 * j + tq, col = 2 * (64 * wn + (p & ~15) + pf_col_pair(p & 15));
            *reinterpret_cast<float2*>(po + h0 * D + col) = make_float2(acc[j][0], acc[j][1]);
            *reinterpret_cast<float2*>(po + h1 * D + col) = make_float2(acc[j][2], acc[j][3]);
        }
        if (tq == 0 && wn == 0) {
            ml[h0] = om[0]; ml[h1] = om[1]; ml[32 + h0] = ol[0]; ml[32 + h1] = ol[1];
            if (!CL && !direct) { a.pm[pb + h0] = om[0]; a.pm[pb + h1] = om[1]; a.pl[pb + h0] = ol[0]; a.pl[pb + h1] = ol[1]; }
        }
    }
    const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    if (CL) {
        __syncthreads();
        cl_arrive();
        cl_wait();
    } else if (!direct) {                                                // the last piece of the row merges (split_kernel's ticket)
        int* flag = reinterpret_cast<int*>(sm + PF_SM_HAS);                 // outside the scalars below
        __threadfence();
        __syncthreads();
        if (tid == 0) *flag = atomicAdd(a.ticket + r, 1) == need - 1;
        __syncthreads();
        if (!*flag) return;
        __threadfence();
        if (tid == 0) atomicExch(a.ticket + r, 0);
    } else {
        __syncthreads();
    }
    // the scalars of all 32 heads
    if (tid < 32) {
        const float sink = a.sink[tid];
        if (direct) {
            float cm, cl;
            if (CL) {
                cm = __uint_as_float(ld_peer(ml + tid, NCOMP)); cl = __uint_as_float(ld_peer(ml + 32 + tid, NCOMP));
            } else { cm = ml[tid]; cl = ml[32 + tid]; }
            const bool act = cl > 0.f;                                   // merge_direct_swa
            const float nm = act ? fmaxf(NINF, cm) : NINF, bb = act ? texp(__fsub_rn(cm, nm)) : 0.f, l = __fmul_rn(bb, cl);
            const float top = fmaxf(nm, sink), af = nm == NINF ? 0.f : texp(__fsub_rn(nm, top));
            abf[tid] = bb;
            abf[2 * NCH * 32 + tid] = af;
            abf[(2 * NCH + 1) * 32 + tid] = __fmaf_rn(l, af, sink == NINF ? 0.f : texp(__fsub_rn(sink, top)));
        } else {
            float pm[NCH], pl[NCH];
#pragma unroll
            for (int cc = 0; cc < NCH; ++cc) {
                const bool w = works(cc);
                if (CL) {
                    pm[cc] = w ? __uint_as_float(ld_peer(ml + tid, cc)) : NINF; pl[cc] = w ? __uint_as_float(ld_peer(ml + 32 + tid, cc)) : 0.f;
                } else {
                    const long long b = (static_cast<long long>(cc) * a.R + r) * 32 + tid;
                    pm[cc] = w ? __ldcg(a.pm + b) : NINF; pl[cc] = w ? __ldcg(a.pl + b) : 0.f;
                }
            }
            wr_chain(pm, pl, sink, abf, tid);
        }
    }
    // a warp takes 128 columns of a head at a time: all of them (W1, the window alone), or this block's fifth
    const int first = CL ? c : 0, step = CL ? NCH : 1;
    constexpr int UB = CL ? 2 : 4;
    auto load = [&](int seg, float4 (&v)[NCH]) {
        const int h = seg >> 2, d = (seg & 3) * 128 + 4 * lane;
#pragma unroll
        for (int cc = 0; cc < NCH; ++cc) {
            if (direct ? cc != NCOMP : !works(cc)) { v[cc] = make_float4(0.f, 0.f, 0.f, 0.f); continue; }
            if (CL) {
                v[cc] = wr_peer4(sb + WR_SM_PO + (h * D + d) * 4, cc);
            } else if (direct) {
                v[cc] = *reinterpret_cast<const float4*>(sm + WR_SM_PO + (h * D + d) * 4);
            } else {
                v[cc] = __ldcg(reinterpret_cast<const float4*>(a.po + ((static_cast<long long>(cc) * a.R + r) * 32 + h) * D + d));
            }
        }
    };
    bool synced = false;
#pragma unroll 1
    for (int i = warp; first + step * i < 128; i += 8 * UB) {
        float4 v[UB][NCH];
        uint2 su[UB];
#pragma unroll
        for (int u = 0; u < UB; ++u) {
            const int seg = first + step * (i + 8 * u);
            if (seg < 128) { load(seg, v[u]); su[u] = wr_signs(a, seg >> 2, (seg & 3) * 128 + 4 * lane); }
        }
        if (!synced) { __syncthreads(); synced = true; }                 // the scalars are written; the first loads are on their way
#pragma unroll
        for (int u = 0; u < UB; ++u) {
            const int seg = first + step * (i + 8 * u);
            if (seg >= 128) break;
            const int h = seg >> 2, d = (seg & 3) * 128 + 4 * lane;
            float x[4];
            if (direct) {
                const float bb = abf[h], af = abf[2 * NCH * 32 + h], den = abf[(2 * NCH + 1) * 32 + h];
                const float4 w = v[u][NCOMP];
                x[0] = div_full(__fmul_rn(__fmul_rn(w.x, bb), af), den);
                x[1] = div_full(__fmul_rn(__fmul_rn(w.y, bb), af), den);
                x[2] = div_full(__fmul_rn(__fmul_rn(w.z, bb), af), den);
                x[3] = div_full(__fmul_rn(__fmul_rn(w.w, bb), af), den);
            } else {
                wr_sum(abf, h, v[u], x);
            }
            wr_emit(a, sm_cs, r, h, d, x, su[u], lane);
        }
    }
    if (CL) {                                                            // a peer may still read this block's sums
        __syncthreads();
        cl_arrive();
        cl_wait();
    }
}
