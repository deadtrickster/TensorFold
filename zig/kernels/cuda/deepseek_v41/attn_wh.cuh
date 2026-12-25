// SPDX-License-Identifier: Apache-2.0
// Attention when replies are written, few rows (up to 4): split_kernel's bytes with 16 heads a block and two tiles of 32 keys at a time.
// A row's 5 pieces x 2 head halves (CS = 2: x 2 column halves) are clusters of five blocks, one a piece. Each warp scores the 16 heads
// against 8 keys of its tile, the two tiles' running maxima follow in split_kernel's order, then each warp adds both tiles, one after the
// other, to its own 64 (CS = 2: 32) columns. The merge is attn_wr.cuh's, a fifth of the segments a block.
// Shared memory: the keys go from registers straight into bf16; the next pair is on its way behind the products.
#pragma once

constexpr int WH_SM_Q = 0;                              // [16][512] bf16 by place
constexpr int WH_SM_KV = 16384;                         // [2][32][512] bf16 by place
constexpr int WH_SM_P = WH_SM_KV + 65536;               // [2][16][32] bf16
constexpr int WH_SM_TMAX = WH_SM_P + 2048;              // [2][4][16] fp32
constexpr int WH_SM_WSUM = WH_SM_TMAX + 512;            // [2][4][16] fp32
constexpr int WH_SM_PHYS = WH_SM_WSUM + 512;            // [128] int32
constexpr int WH_SM_HAS = WH_SM_PHYS + 512;             // [4] int32
constexpr int WH_SM_CS = WH_SM_HAS + 64;                // [64] fp32
constexpr int WH_SM_ML = WH_SM_CS + 256;                // [32] m, [32] l (16 used)
constexpr int WH_SM_ABF = WH_SM_ML + 256;               // wr_chain's table
constexpr int WH_SMEM = WH_SM_ABF + 12 * 128 + 64;      // 87,680 B
constexpr int WH_SM_PO = 0;                             // after the products: [16][512] fp32
static_assert(WH_SMEM == 87680 && WH_SMEM % 128 == 0 && 16 * D * 4 <= WH_SM_P, "shared memory");

struct WhRaw { uint2 v[10]; uint2 sc; };                // a thread's 72 or 80 bytes of a stored key and the key's scales

__device__ __forceinline__ void wh_load(WhRaw& w, const uint8_t* V, const uint8_t* S, long long vs, long long ss, int row, int lane8) {
    const uint2* v = reinterpret_cast<const uint2*>(V + (row >= 0 ? row : 0) * vs);
    const uint2 z = make_uint2(0u, 0u);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const int u = 8 * i + lane8;
        w.v[2 * i] = row >= 0 ? v[2 * u] : z;
        w.v[2 * i + 1] = row >= 0 ? v[2 * u + 1] : z;
    }
    const int u = 24 + lane8, at = u < NOPE / 16 ? 2 * u : NOPE / 8 + 4 * (u - NOPE / 16);
#pragma unroll
    for (int e = 0; e < 4; ++e) w.v[6 + e] = row >= 0 && (e < 2 || lane8 >= 4) ? v[at + e] : z;
    w.sc = row >= 0 ? *reinterpret_cast<const uint2*>(S + row * ss) : z;
}

// pf_dequant_tile from registers, into tile t of the pair
__device__ __forceinline__ void wh_unpack(uint8_t* kv, const WhRaw& w, int key, int lane8) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int u = 8 * i + lane8;
        uint4 o0, o1;
        if (u < NOPE / 16) {
            const uint2 r0 = w.v[2 * i], r1 = w.v[2 * i + 1];
            const int j = u >> 2;
            const float s = pow2b(((j < 4 ? w.sc.x : w.sc.y) >> ((j & 3) * 8)) & 0xffu);
            o0 = make_uint4(deq2(r0.x & 0xffffu, s, s), deq2(r0.y & 0xffffu, s, s), deq2(r1.x & 0xffffu, s, s), deq2(r1.y & 0xffffu, s, s));
            o1 = make_uint4(deq2(r0.x >> 16, s, s), deq2(r0.y >> 16, s, s), deq2(r1.x >> 16, s, s), deq2(r1.y >> 16, s, s));
        } else {
            o0 = make_uint4(w.v[6].x, w.v[7].x, w.v[8].x, w.v[9].x);
            o1 = make_uint4(w.v[6].y, w.v[7].y, w.v[8].y, w.v[9].y);
        }
        const bool up = lane8 < 4;
        const int b = up ? 0 : 1;
        *reinterpret_cast<uint4*>(kv + pf_kswz(key, pf_chunk(u, b))) = pf_sel(up, o0, o1);
        *reinterpret_cast<uint4*>(kv + pf_kswz(key, pf_chunk(u, b ^ 1))) = pf_sel(up, o1, o0);
    }
}

template <bool ROWS, int CS>
__device__ __forceinline__ void wh_body(const Args& a) {
    extern __shared__ __align__(16) uint8_t sm[];
    constexpr int JN = 4 / CS;                                           // 16-column units a warp
    const int r = blockIdx.z, band = blockIdx.y / CS, side = blockIdx.y % CS, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wt = warp >> 2, wn = warp & 3, g = lane >> 2, tq = lane & 3, key = tid >> 3, lane8 = tid & 7;
    const int c = static_cast<int>(cl_rank());
    const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(sm));
    float* sm_cs = reinterpret_cast<float*>(sm + WH_SM_CS);
    float* ml = reinterpret_cast<float*>(sm + WH_SM_ML);
    float* abf = reinterpret_cast<float*>(sm + WH_SM_ABF);
    float* tmax = reinterpret_cast<float*>(sm + WH_SM_TMAX);
    float* wsum = reinterpret_cast<float*>(sm + WH_SM_WSUM);
    int* phys = reinterpret_cast<int*>(sm + WH_SM_PHYS);
    int* has = reinterpret_cast<int*>(sm + WH_SM_HAS);
    const float NINF = -INFINITY;
    // what the first steps and the merge need, all asked for at once
    int tk = -1;
    if (tid < CH && c < NCOMP && c * CH + tid < a.ts && a.has_comp) tk = a.tok[static_cast<long long>(r) * a.ts + c * CH + tid];
    const int cnt = a.has_comp ? a.cnt[r] : 0;
    const float sink = tid < 16 ? a.sink[16 * band + tid] : 0.f;
    constexpr int NSEG = 64 / CS, SEGS = CS == 1 ? 2 : 1;                 // this cluster's pieces of 128 columns; a warp's of them
    auto seg_h = [&](int s) { return CS == 1 ? s >> 2 : s >> 1; };
    auto seg_d = [&](int s) { return CS == 1 ? (s & 3) * 128 : (2 * side + (s & 1)) * 128; };
    uint2 su[SEGS];
#pragma unroll
    for (int k = 0; k < SEGS; ++k) {
        const int s = c + NCH * (warp + 8 * k);
        su[k] = s < NSEG ? wr_signs(a, 16 * band + seg_h(s), seg_d(s) + 4 * lane) : make_uint2(0u, 0u);
    }
    const uint4* q4 = reinterpret_cast<const uint4*>(a.q + (static_cast<long long>(r) * 32 + 16 * band + (tid >> 4)) * D);
    uint4 qv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) qv[i] = q4[16 * i + (tid & 15)];
    auto works = [&](int cc) { return cc == NCOMP || cc * CH < cnt; };
    const bool mine = works(c);
    const int at = row_pos<ROWS>(a, r);
    const float* csr = a.cs + static_cast<long long>(at) * a.csst;
    if (tid < 64) sm_cs[tid] = csr[tid];
    float acc[2 * JN][4];
#pragma unroll
    for (int j = 0; j < 2 * JN; ++j)
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.0f;
    float om0 = NINF, om1 = NINF, l0 = 0.f, l1 = 0.f;
    if (mine) {
        if (tid < CH) {
            const long long sl = ROWS ? a.sl[r] : 0;
            int row = -1;
            if (c < NCOMP) {
                if (c * CH + tid < cnt && tk >= 0)
                    row = a.psh > 0 ? ((a.pt + (ROWS ? sl * a.pts : 0))[tk >> a.psh] << a.psh) + (tk & ((1 << a.psh) - 1)) : tk;
            } else {
                const int lo = max(a.lo[r], at - (WINDOW - 1)), p = at - (WINDOW - 1) + tid;
                if (p >= lo && p >= 0) row = (p & (a.ring - 1)) + (ROWS ? static_cast<int>(sl) * a.ring : 0);
            }
            phys[tid] = row;
            const int any = __any_sync(FULL, row >= 0) ? 1 : 0;
            if (lane == 0) has[warp] = any;
        }
        __syncthreads();                                                 // rows, the rotation
        {                                                                // q by place: a head's words come in as 16 threads x 4, go out as chunks
            // unit u (32 bytes, 16 columns) holds columns 16 u ..; a thread has half a unit: x (even tid) or y (odd); its neighbour has the rest
            const int hl = tid >> 4, w16 = tid & 15;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int x16 = 16 * i + w16, u = x16 >> 1, half = x16 & 1;
                uint4 v = qv[i];
                if (i == 3 && w16 >= 8) {                                // columns 448 to 511: rope_word's rotation
                    const int j = 4 * (w16 - 8);
                    v = make_uint4(rope_word(v.x, sm_cs, j), rope_word(v.y, sm_cs, j + 1), rope_word(v.z, sm_cs, j + 2), rope_word(v.w, sm_cs, j + 3));
                }
                // chunk (u, 0) = x.x x.z y.x y.z, chunk (u, 1) = x.y x.w y.y y.w
                *reinterpret_cast<uint2*>(sm + WH_SM_Q + pf_swz(hl, pf_chunk(u, 0)) + 8 * half) = make_uint2(v.x, v.z);
                *reinterpret_cast<uint2*>(sm + WH_SM_Q + pf_swz(hl, pf_chunk(u, 1)) + 8 * half) = make_uint2(v.y, v.w);
            }
        }
        const bool comp = c < NCOMP;
        const uint8_t* V = comp ? a.cv : a.sv;
        const uint8_t* S = comp ? a.csc : a.ssc;
        const long long vs = comp ? a.cvs : a.svs, ss = comp ? a.css : a.sss;
        WhRaw raw[2];
        wh_load(raw[0], V, S, vs, ss, phys[key], lane8);
        wh_load(raw[1], V, S, vs, ss, phys[32 + key], lane8);
        const int qr = lane & 15, kr = 8 * wn + (lane & 7), half = (lane >> 3) & 1, q_sub = lane >> 4;
        const int vkey = 16 * half + 4 * ((lane & 7) >> 1) + (lane & 1);
        const uint32_t kv_mine = sb + WH_SM_KV + wt * 32768;
#pragma unroll
        for (int pr = 0; pr < 2; ++pr) {
            wh_unpack(sm + WH_SM_KV, raw[0], key, lane8);
            wh_unpack(sm + WH_SM_KV + 32768, raw[1], key, lane8);
            if (pr == 0) {                                               // the next pair is on its way behind the products
                wh_load(raw[0], V, S, vs, ss, phys[64 + key], lane8);
                wh_load(raw[1], V, S, vs, ss, phys[96 + key], lane8);
            }
            const int tile = 2 * pr + wt;
            const bool ha = has[2 * pr] != 0, hb = has[2 * pr + 1] != 0;
            __syncthreads();
            float sv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            uint32_t qa[4], kb[2];
#pragma unroll 4
            for (int s = 0; s < 32; ++s) {
                qmm_frag::ldmatrix4(qa, sb + WH_SM_Q + pf_swz(qr, 2 * s + q_sub));
                qmm_frag::ldmatrix2(kb, kv_mine + pf_kswz(kr, 2 * s + half));
                qmm_frag::mma(sv, qa, kb[0], kb[1]);
            }
            const int kc = 8 * wn + 2 * tq;
            const bool v0 = phys[tile * PF_KT + kc] >= 0, v1 = phys[tile * PF_KT + kc + 1] >= 0;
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
                tmax[warp * 16 + g] = m0;
                tmax[warp * 16 + g + 8] = m1;
            }
            __syncthreads();
            // the running maximum over the first tile, then the second: every warp needs both factors
            float al0[2], al1[2], nm0[2], nm1[2];
            bool act0[2], act1[2];
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const float* tm = tmax + t * 64 + g;
                const float t0 = fmaxf(fmaxf(tm[0], tm[16]), fmaxf(tm[32], tm[48])), t1 = fmaxf(fmaxf(tm[8], tm[24]), fmaxf(tm[40], tm[56]));
                act0[t] = t0 != NINF;
                act1[t] = t1 != NINF;
                nm0[t] = act0[t] ? fmaxf(om0, t0) : om0;
                nm1[t] = act1[t] ? fmaxf(om1, t1) : om1;
                al0[t] = act0[t] ? (om0 == NINF ? 0.0f : texp(__fsub_rn(om0, nm0[t]))) : 1.0f;
                al1[t] = act1[t] ? (om1 == NINF ? 0.0f : texp(__fsub_rn(om1, nm1[t]))) : 1.0f;
                om0 = nm0[t];
                om1 = nm1[t];
            }
            const float n0 = wt ? nm0[1] : nm0[0], n1 = wt ? nm1[1] : nm1[0];
            const bool c0 = wt ? act0[1] : act0[0], c1 = wt ? act1[1] : act1[0];
            const float p0 = (v0 && c0) ? texp(__fsub_rn(sv[0], n0)) : 0.0f, p1 = (v1 && c0) ? texp(__fsub_rn(sv[1], n0)) : 0.0f;
            const float p2 = (v0 && c1) ? texp(__fsub_rn(sv[2], n1)) : 0.0f, p3 = (v1 && c1) ? texp(__fsub_rn(sv[3], n1)) : 0.0f;
            float a0 = __fadd_rn(p0, p1), a1 = __fadd_rn(p2, p3);
            a0 = __fadd_rn(a0, __shfl_xor_sync(FULL, a0, 2));
            a1 = __fadd_rn(a1, __shfl_xor_sync(FULL, a1, 2));
            a0 = __fadd_rn(a0, __shfl_xor_sync(FULL, a0, 1));
            a1 = __fadd_rn(a1, __shfl_xor_sync(FULL, a1, 1));
            if (tq == 0) {
                wsum[warp * 16 + g] = a0;
                wsum[warp * 16 + g + 8] = a1;
            }
            const __nv_bfloat162 lo2 = __floats2bfloat162_rn(p0, p1), hi2 = __floats2bfloat162_rn(p2, p3);
            const int pp = pf_place_pair(kc >> 1);
            reinterpret_cast<uint32_t*>(sm + WH_SM_P + wt * 1024 + pf_swz32(g, pp >> 2))[pp & 3] = *reinterpret_cast<const uint32_t*>(&lo2);
            reinterpret_cast<uint32_t*>(sm + WH_SM_P + wt * 1024 + pf_swz32(g + 8, pp >> 2))[pp & 3] = *reinterpret_cast<const uint32_t*>(&hi2);
            __syncthreads();
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                if (t ? hb : ha) {
                    const float* w = wsum + t * 64 + g;
                    l0 = __fmaf_rn(l0, al0[t], __fadd_rn(__fadd_rn(w[0], w[32]), __fadd_rn(w[16], w[48])));
                    l1 = __fmaf_rn(l1, al1[t], __fadd_rn(__fadd_rn(w[8], w[40]), __fadd_rn(w[24], w[56])));
#pragma unroll
                    for (int j = 0; j < 2 * JN; ++j) {
                        acc[j][0] = __fmul_rn(acc[j][0], al0[t]);
                        acc[j][1] = __fmul_rn(acc[j][1], al0[t]);
                        acc[j][2] = __fmul_rn(acc[j][2], al1[t]);
                        acc[j][3] = __fmul_rn(acc[j][3], al1[t]);
                    }
                    uint32_t pa[4], vb[4];
#pragma unroll
                    for (int b = 0; b < 2; ++b) {
                        qmm_frag::ldmatrix4(pa, sb + WH_SM_P + t * 1024 + pf_swz32(qr, 2 * b + q_sub));
#pragma unroll
                        for (int jj = 0; jj < JN; ++jj) {
                            const int unit = 16 * side + JN * warp + jj;
                            qmm_frag::ldmatrix4t(vb, sb + WH_SM_KV + t * 32768 + pf_kswz(vkey + 2 * b, 2 * unit + q_sub));
                            qmm_frag::mma(acc[2 * jj], pa, vb[0], vb[1]);
                            qmm_frag::mma(acc[2 * jj + 1], pa, vb[2], vb[3]);
                        }
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < 2 * JN; ++j)                     // split_kernel adds the tile's zeros: only -0 becomes +0
                        for (int e = 0; e < 4; ++e) acc[j][e] = __fadd_rn(acc[j][e], 0.0f);
                }
            }
            __syncthreads();
        }
    }
    const bool direct = (a.flags & 2) && !(a.has_comp && cnt > 0);
    if (mine) {
        float* po = reinterpret_cast<float*>(sm + WH_SM_PO);
#pragma unroll
        for (int j = 0; j < 2 * JN; ++j) {
            const int p = 4 * (2 * (16 * side + JN * warp) + j) + tq, col = 2 * ((p & ~15) + pf_col_pair(p & 15));
            *reinterpret_cast<float2*>(po + g * D + col) = make_float2(acc[j][0], acc[j][1]);
            *reinterpret_cast<float2*>(po + (g + 8) * D + col) = make_float2(acc[j][2], acc[j][3]);
        }
        if (tq == 0 && warp == 0) { ml[g] = om0; ml[g + 8] = om1; ml[32 + g] = l0; ml[40 + g] = l1; }
    }
    __syncthreads();
    cl_arrive();
    cl_wait();
    auto peer_ml = [&](int cc, int i) {
        return __uint_as_float(ld_peer(ml + i, cc));
    };
    if (tid < 16) {
        if (direct) {
            const float cm = peer_ml(NCOMP, tid), cw = peer_ml(NCOMP, 32 + tid);
            const bool act = cw > 0.f;                                   // merge_direct_swa
            const float nm = act ? fmaxf(NINF, cm) : NINF, bb = act ? texp(__fsub_rn(cm, nm)) : 0.f, l = __fmul_rn(bb, cw);
            const float top = fmaxf(nm, sink), af = nm == NINF ? 0.f : texp(__fsub_rn(nm, top));
            abf[tid] = bb;
            abf[2 * NCH * 32 + tid] = af;
            abf[(2 * NCH + 1) * 32 + tid] = __fmaf_rn(l, af, sink == NINF ? 0.f : texp(__fsub_rn(sink, top)));
        } else {
            float pm[NCH], pl[NCH];
#pragma unroll
            for (int cc = 0; cc < NCH; ++cc) { pm[cc] = works(cc) ? peer_ml(cc, tid) : NINF; pl[cc] = works(cc) ? peer_ml(cc, 32 + tid) : 0.f; }
            wr_chain(pm, pl, sink, abf, tid);
        }
    }
    float4 v[SEGS][NCH];
#pragma unroll
    for (int k = 0; k < SEGS; ++k) {
        const int s = c + NCH * (warp + 8 * k);
        if (s < NSEG) {
            const int at4 = seg_h(s) * D + seg_d(s) + 4 * lane;
#pragma unroll
            for (int cc = 0; cc < NCH; ++cc) {
                if (direct ? cc != NCOMP : !works(cc)) { v[k][cc] = make_float4(0.f, 0.f, 0.f, 0.f); continue; }
                v[k][cc] = wr_peer4(sb + WH_SM_PO + at4 * 4, cc);
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < SEGS; ++k) {
        const int s = c + NCH * (warp + 8 * k);
        if (s < NSEG) {
            const int h = seg_h(s);
            float x[4];
            if (direct) {
                const float bb = abf[h], af = abf[2 * NCH * 32 + h], den = abf[(2 * NCH + 1) * 32 + h];
                const float4 w = v[k][NCOMP];
                x[0] = div_full(__fmul_rn(__fmul_rn(w.x, bb), af), den);
                x[1] = div_full(__fmul_rn(__fmul_rn(w.y, bb), af), den);
                x[2] = div_full(__fmul_rn(__fmul_rn(w.z, bb), af), den);
                x[3] = div_full(__fmul_rn(__fmul_rn(w.w, bb), af), den);
            } else {
                wr_sum(abf, h, v[k], x);
            }
            wr_emit(a, sm_cs, r, 16 * band + h, seg_d(s) + 4 * lane, x, su[k], lane);
        }
    }
    __syncthreads();                                                     // a peer may still read this block's sums
    cl_arrive();
    cl_wait();
}
