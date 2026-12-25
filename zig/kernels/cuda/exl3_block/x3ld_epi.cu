// x3ld with gateup_epilogue / down_combine fused in its tail (TF_DSV41_X3LD_EPI=1, default off): 2 launches, same bits.

// Preconditions (host binding checks): NT 8, gate/up mats 2, down mats 1, SK 1; down skips rows with no live slot.

#include "x3ld.cu"
#include "exl3_experts.cu"

namespace dsv41_x3ld_epi {

using dsv41_x3ld::ld_tiles;
using dsv41_x3ld::W;
using tf_exl3_experts::bf16r;
using tf_exl3_experts::fwht128;
using tf_exl3_experts::HAD_SCALE;
using tf_exl3_experts::store_out;

__device__ __forceinline__ int atomic_add_release_gpu(int* p, int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int old;
    asm volatile("atom.release.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
#else
    __threadfence();
    return atomicAdd(p, v);
#endif
}

__device__ __forceinline__ void fence_acq_gpu() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
#else
    __threadfence();
#endif
}

__device__ __forceinline__ void st_f4_evict_last(float* p, float4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;\n"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
#else
    *reinterpret_cast<float4*>(p) = v;
#endif
}

// The epilogue operands (one struct by value; the unused ones 0).
struct Epi {
    const int* pick;      // int32 [rows, slots]
    const half* sv0;      // gate/up: svh_g [E, N]; down: svh_d [E, N]
    const half* sv1;      // gate/up: svh_u [E, N]
    const half* sd;       // gate/up: suh_d [E, N]
    half* xd;             // gate/up: Xd fp16 [P, N]
    float* y;             // down: y fp32 [P, N]
    const float* wts;     // down: [rows, slots]
    void* out;            // down: [rows, N] fp32 or bf16
    int* ticket;          // int32, zero between launches: the last arriver resets its word (threadFenceReduction)
    int E;
    float limit;
    int act_mode;
};

// What a gate/up launch with FILL knows of the down launch after it: its pointer and width tables, its shape, and how many
// of its column blocks (128 columns of every picked expert each) to fetch into L2.
struct Fill {
    const int64_t* tp;
    const int* k2;
    int K, N, blocks;
};

// Block `idle` of a gate/up launch's blocks that have no expert: they start when every other block of the launch has, so
// they have the memory while the last ones finish and the down launch has yet to begin. One expert's tiles of one column
// block of the down matrix, in the order the down launch takes them; nothing is written. K / 16 rows of tiles, a thread a row.
__device__ __forceinline__ void fill_down(const Fill& f, const int* __restrict__ uids, int cnt, int idle) {
    if (idle >= f.blocks * cnt || threadIdx.x >= f.K >> 4) return;
    const int e = __ldcg(uids + idle % cnt), nb = idle / cnt, bytes = 16 * f.k2[e]; // a tile
    const char* p = reinterpret_cast<const char*>(f.tp[e]) + ((size_t)threadIdx.x * (f.N >> 4) + nb * 8) * bytes;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(8 * bytes) : "memory");
#else
    for (int o = 0; o < 8 * bytes; o += 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(p + o));
#endif
}

// gateup_epilogue_kernel's body for program (p, blk) on one warp (Z read through L2: other CTAs wrote it).
__device__ __forceinline__ void gateup_block(const float* __restrict__ Z, int e, const half* __restrict__ svh_g,
                                             const half* __restrict__ svh_u, const half* __restrict__ suh_d,
                                             half* __restrict__ xd, int p, int blk, int lane, int P, int N, int SK,
                                             float limit, int act_mode) {
    const int n = blk * 128 + 4 * lane;
    float gv[4], uv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float sg = 0.f, su = 0.f;
        for (int s = 0; s < SK; ++s) {
            sg += __ldcg(Z + ((size_t)(0 * SK + s) * P + p) * N + n + j);
            su += __ldcg(Z + ((size_t)(1 * SK + s) * P + p) * N + n + j);
        }
        gv[j] = sg;
        uv[j] = su;
    }
    fwht128(gv, lane);
    fwht128(uv, lane);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float act;
        if (act_mode == 0) {
            float gg = fminf(bf16r(gv[j] * HAD_SCALE * __half2float(svh_g[(size_t)e * N + n + j])), limit);
            float uu = fminf(fmaxf(bf16r(uv[j] * HAD_SCALE * __half2float(svh_u[(size_t)e * N + n + j])), -limit),
                             limit);
            act = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
        } else {
            float gg = fminf(gv[j] * HAD_SCALE * __half2float(svh_g[(size_t)e * N + n + j]), limit);
            float uu = fminf(fmaxf(uv[j] * HAD_SCALE * __half2float(svh_u[(size_t)e * N + n + j]), -limit), limit);
            act = gg / (1.f + expf(-gg)) * uu;
        }
        v[j] = act * __half2float(suh_d[(size_t)e * N + n + j]);
    }
    fwht128(v, lane);
    half* o = xd + (size_t)p * N + n;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __syncwarp();
    if ((reinterpret_cast<uintptr_t>(Z) & 127u) == 0u) {
        for (int ci = lane; ci < 8 * SK; ci += 32) {
            const int ms = ci >> 2, cl = ci & 3;
            const float* zp = Z + ((size_t)ms * P + p) * N + blk * 128 + cl * 32;
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(zp) : "memory");
        }
    }
#endif
}

// The arrival of a gate/up CTA in the WIDE form: release (its Z) and acquire (the other CTAs') in the one atomic.
__device__ __forceinline__ int atomic_add_acq_rel_gpu(int* p, int v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(v) : "memory");
    return old;
#else
    __threadfence();
    const int old = atomicAdd(p, v);
    __threadfence();
    return old;
#endif
}

// Four fp16 values in one 8-byte load.
__device__ __forceinline__ void ldg_h4(const half* p, float (&v)[4]) {
    const uint2 w = __ldg(reinterpret_cast<const uint2*>(p));
    const half2 a = *reinterpret_cast<const half2*>(&w.x), b = *reinterpret_cast<const half2*>(&w.y);
    v[0] = __half2float(__low2half(a));
    v[1] = __half2float(__high2half(a));
    v[2] = __half2float(__low2half(b));
    v[3] = __half2float(__high2half(b));
}

// gateup_block with a load or a store for four columns where it has one for each (TF_DSV41_X3LD_EPI_GU_WIDE): the same
// sums in the same order. After jayleaton/deepseek-v41-tensorfold-spark patch 0103 (load4_h2f / store4_f2h there).
__device__ __forceinline__ void gateup_block_wide(const float* __restrict__ Z, int e, const half* __restrict__ svh_g,
                                                  const half* __restrict__ svh_u, const half* __restrict__ suh_d,
                                                  half* __restrict__ xd, int p, int blk, int lane, int P, int N, int SK,
                                                  float limit, int act_mode) {
    const int n = blk * 128 + 4 * lane;
    float gv[4] = {0.f, 0.f, 0.f, 0.f}, uv[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < SK; ++s) {
        const float4 zg = __ldcg(reinterpret_cast<const float4*>(Z + ((size_t)(0 * SK + s) * P + p) * N + n));
        const float4 zu = __ldcg(reinterpret_cast<const float4*>(Z + ((size_t)(1 * SK + s) * P + p) * N + n));
        gv[0] += zg.x; gv[1] += zg.y; gv[2] += zg.z; gv[3] += zg.w;
        uv[0] += zu.x; uv[1] += zu.y; uv[2] += zu.z; uv[3] += zu.w;
    }
    float hg[4], hu[4], hd[4];
    ldg_h4(svh_g + (size_t)e * N + n, hg);
    ldg_h4(svh_u + (size_t)e * N + n, hu);
    ldg_h4(suh_d + (size_t)e * N + n, hd);
    fwht128(gv, lane);
    fwht128(uv, lane);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float act;
        if (act_mode == 0) {
            float gg = fminf(bf16r(gv[j] * HAD_SCALE * hg[j]), limit);
            float uu = fminf(fmaxf(bf16r(uv[j] * HAD_SCALE * hu[j]), -limit), limit);
            act = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
        } else {
            float gg = fminf(gv[j] * HAD_SCALE * hg[j], limit);
            float uu = fminf(fmaxf(uv[j] * HAD_SCALE * hu[j], -limit), limit);
            act = gg / (1.f + expf(-gg)) * uu;
        }
        // rounded before fwht128 adds it, as gateup_block's is (there the product sits in another basic block): in one block
        // the compiler would join it to the first addition, and one value in some thousands comes out different
        v[j] = __fmul_rn(act, hd[j]);
    }
    fwht128(v, lane);
    uint2 o;
    *reinterpret_cast<half2*>(&o.x) = __halves2half2(__float2half_rn(v[0] * HAD_SCALE), __float2half_rn(v[1] * HAD_SCALE));
    *reinterpret_cast<half2*>(&o.y) = __halves2half2(__float2half_rn(v[2] * HAD_SCALE), __float2half_rn(v[3] * HAD_SCALE));
    *reinterpret_cast<uint2*>(xd + (size_t)p * N + n) = o;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __syncwarp();
    if ((reinterpret_cast<uintptr_t>(Z) & 127u) == 0u) {
        for (int ci = lane; ci < 8 * SK; ci += 32) {
            const int ms = ci >> 2, cl = ci & 3;
            const float* zp = Z + ((size_t)ms * P + p) * N + blk * 128 + cl * 32;
            asm volatile("discard.global.L2 [%0], 128;" :: "l"(zp) : "memory");
        }
    }
#endif
}

// MODE 0: gate/up + gateup_epilogue; 1: down + down_combine (OutT the combine's output). WIDE: MODE 0's other form.
// FILL: MODE 0 with one plane of blocks more than experts (gridDim.z = P + 1), the blocks past the last expert fill_down.
template <int CB, int NT, int PD, int LO, int HI, int MODE, typename OutT, bool WIDE = false, bool FILL = false>
__device__ __forceinline__ void epi_body(const half* __restrict__ X0, const half* __restrict__ X1,
                                         const int64_t* __restrict__ TP0, const int64_t* __restrict__ TP1,
                                         const int* __restrict__ K2_0, const int* __restrict__ K2_1,
                                         const int* __restrict__ uids, const int* __restrict__ ucount,
                                         const int* __restrict__ members, float* __restrict__ Z, int K, int N, int P,
                                         int SK, int maxm, int slots, const Epi& a, const Fill* fill = nullptr) {
    static_assert(NT == 8, "a CTA's columns are one 128-column Hadamard block");
    // ---- ld_kernel<CB, NT, PD, LO, HI, 0>, verbatim but for the Z store in MODE 1 ----
    // 0113: MODE 1 (down) swizzles (u, nb) so all experts for a column block finish together in L2 (~10x smaller a.y footprint).
    const int u = (MODE == 1) ? blockIdx.x : blockIdx.z;
    const int nb = (MODE == 1) ? blockIdx.z : blockIdx.x;
    const int nb_cnt = (MODE == 1) ? gridDim.z : gridDim.x;
    const int MT = (maxm + 15) / 16;
    const int mtile = blockIdx.y % MT;
    const int split = (blockIdx.y / MT) % SK;
    const int mat = blockIdx.y / MT / SK;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

    const int cnt = __ldcg(ucount);
    int at = u;
    if constexpr (FILL) at = min(u, P - 1);                          // the lists end at P
    const int e = __ldcg(uids + at);
    const int m = mtile * 16 + threadIdx.x;
    const int code = threadIdx.x < 16 && m < maxm ? __ldcg(members + at * maxm + m) : -1;
    const int first = __ldcg(members + at * maxm + mtile * 16);
    if constexpr (FILL) {
        if (u >= cnt) {
            fill_down(*fill, uids, cnt, ((u - cnt) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x);
            return;
        }
    }
    if (u >= cnt || first < 0) return;

    __shared__ int rows_sh[16];
    __shared__ int last_sh[16];
    __shared__ int nrows_sh;
    __shared__ __align__(16) float red[W][16][NT * 16];
    if (threadIdx.x < 16) rows_sh[threadIdx.x] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
    if (warp == 0) {
        const unsigned mask = __ballot_sync(0xffffffffu, threadIdx.x < 16 && code >= 0);
        if (lane == 0) nrows_sh = mask ? (32 - __clz(mask)) : 0;
    }

    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? TP1[e] : TP0[e]);
    const int k2 = mat ? K2_1[e] : K2_0[e];
    const half* X = mat ? X1 : X0;
    const int KT = K >> 4, NTILES = N >> 4;
    const int per_split = KT / SK, per_warp = per_split / W;
    const int kt0 = split * per_split + warp * per_warp;
    const int nt0 = nb * NT;
    uint32_t* stage = reinterpret_cast<uint32_t*>(&red[warp][0][0]);

    float acc[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;

    switch (k2) {
#define DSV41_X3LD_EPI_CASE(K2_)                                                                                  \
    case K2_:                                                                                                    \
        if constexpr (K2_ >= LO && K2_ <= HI)                                                                    \
            ld_tiles<CB, K2_, NT, PD, 0>(T, NTILES, kt0, per_warp, nt0, X, K, rows_sh, stage, lane, acc);       \
        else                                                                                                     \
            __trap();                                                                                            \
        break;
        DSV41_X3LD_EPI_CASE(2)
        DSV41_X3LD_EPI_CASE(3)
        DSV41_X3LD_EPI_CASE(4)
        DSV41_X3LD_EPI_CASE(5)
        DSV41_X3LD_EPI_CASE(6)
        DSV41_X3LD_EPI_CASE(7)
        DSV41_X3LD_EPI_CASE(8)
        DSV41_X3LD_EPI_CASE(9)
        DSV41_X3LD_EPI_CASE(10)
        DSV41_X3LD_EPI_CASE(11)
        DSV41_X3LD_EPI_CASE(12)
        DSV41_X3LD_EPI_CASE(13)
        DSV41_X3LD_EPI_CASE(14)
        DSV41_X3LD_EPI_CASE(15)
        DSV41_X3LD_EPI_CASE(16)
#undef DSV41_X3LD_EPI_CASE
        default:
            __trap();
    }

    const int g = lane >> 2, t = lane & 3;
    const int nr = nrows_sh;
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            if (g < nr) {
                red[warp][g][col] = acc[i][h][0];
                red[warp][g][col + 1] = acc[i][h][1];
            }
            if (g + 8 < nr) {
                red[warp][g + 8][col] = acc[i][h][2];
                red[warp][g + 8][col + 1] = acc[i][h][3];
            }
        }
    __syncthreads();

    if constexpr (MODE == 0 && WIDE) {
        // ---- MODE 0 below, four columns an access, one atomic in place of two full fences ----
        for (int idx = threadIdx.x; idx < nr * NT * 4; idx += W * 32) {
            const int row = idx / (NT * 4), col = idx % (NT * 4) * 4;
            const int r = rows_sh[row];
            if (r < 0) continue;
            float4 s = *reinterpret_cast<const float4*>(&red[0][row][col]);
#pragma unroll
            for (int w = 1; w < W; ++w) {
                const float4 z = *reinterpret_cast<const float4*>(&red[w][row][col]);
                s.x += z.x; s.y += z.y; s.z += z.z; s.w += z.w;
            }
            *reinterpret_cast<float4*>(Z + (((size_t)mat * SK + split) * P + r) * N + nt0 * 16 + col) = s;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            int* tk = a.ticket + ((size_t)u * MT + mtile) * gridDim.x + blockIdx.x;
            const int last = atomic_add_acq_rel_gpu(tk, 1) == (int)gridDim.y / MT - 1;   // mats x SK arrivals
            if (last) *tk = 0;
            last_sh[0] = last;
        }
        __syncthreads();
        if (!last_sh[0]) return;
        for (int row = warp; row < nr; row += W) {
            const int p = rows_sh[row];
            if (p < 0) continue;
            const int ep = a.pick[p];
            if (ep < 0 || ep >= a.E) continue;
            gateup_block_wide(Z, ep, a.sv0, a.sv1, a.sd, a.xd, p, blockIdx.x, lane, P, N, SK, a.limit, a.act_mode);
        }
    } else if constexpr (MODE == 0) {
        // ---- Z as ld_kernel stores it ----
        for (int idx = threadIdx.x; idx < nr * NT * 16; idx += W * 32) {
            const int row = idx / (NT * 16), col = idx % (NT * 16);
            const int r = rows_sh[row];
            if (r < 0) continue;
            float s = red[0][row][col];
#pragma unroll
            for (int w = 1; w < W; ++w) s += red[w][row][col];
            Z[(((size_t)mat * SK + split) * P + r) * N + nt0 * 16 + col] = s;
        }
        // ---- the last of the mats x SK CTAs of (u, tile, block): gateup_epilogue for the tile's rows ----
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) {
            int* tk = a.ticket + ((size_t)u * MT + mtile) * gridDim.x + blockIdx.x;
            const int arrivals = gridDim.y / MT;                     // mats x SK
            const int last = atomicAdd(tk, 1) == arrivals - 1;
            if (last) *tk = 0;                                       // every arrival is in: back to zero
            last_sh[0] = last;
        }
        __syncthreads();
        if (!last_sh[0]) return;
        __threadfence();
        for (int row = warp; row < nr; row += W) {
            const int p = rows_sh[row];
            if (p < 0) continue;
            const int ep = a.pick[p];
            if (ep < 0 || ep >= a.E) continue;                       // gateup_epilogue_kernel's exit
            gateup_block(Z, ep, a.sv0, a.sv1, a.sd, a.xd, p, blockIdx.x, lane, P, N, SK, a.limit, a.act_mode);
        }
    } else {
        // ---- down_combine's per-slot part from the complete Z in shared memory (SK 1) ----
        const int n = nb * 128 + 4 * lane;
        for (int row = warp; row < nr; row += W) {
            const int p = rows_sh[row];
            if (p < 0) continue;
            const int ep = a.pick[p];
            if (ep < 0 || ep >= a.E) continue;                       // never a member (down_combine reads its y)
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float z = red[0][row][4 * lane + j];                 // ld_kernel's Z value
#pragma unroll
                for (int w = 1; w < W; ++w) z += red[w][row][4 * lane + j];
                v[j] = z;
            }
            fwht128(v, lane);
            const uint2 sv = __ldg(reinterpret_cast<const uint2*>(a.sv0 + (size_t)ep * N + n));
            const half2 s0 = *reinterpret_cast<const half2*>(&sv.x);
            const half2 s1 = *reinterpret_cast<const half2*>(&sv.y);
            float4 out4;
            out4.x = v[0] * HAD_SCALE * __half2float(__low2half(s0));
            out4.y = v[1] * HAD_SCALE * __half2float(__high2half(s0));
            out4.z = v[2] * HAD_SCALE * __half2float(__low2half(s1));
            out4.w = v[3] * HAD_SCALE * __half2float(__high2half(s1));
            st_f4_evict_last(a.y + (size_t)p * N + n, out4);
        }
        // ---- a ticket per (row, block): the arrival of the row's last live slot combines it ----
        __syncthreads();
        if (threadIdx.x < nr) {
            int last = 0;
            const int p = rows_sh[threadIdx.x];
            if (p >= 0 && a.pick[p] >= 0 && a.pick[p] < a.E) {
                const int r = p / slots;
                int live = 0;
                for (int q = 0; q < slots; ++q) {
                    const int eq = a.pick[r * slots + q];
                    live += eq >= 0 && eq < a.E;
                }
                int* tk = a.ticket + (size_t)r * nb_cnt + nb;
                last = atomic_add_release_gpu(tk, 1) == live - 1;
                if (last) *tk = 0;
            }
            last_sh[threadIdx.x] = last;
        }
        __syncthreads();
        bool fenced = false;
        OutT* out = reinterpret_cast<OutT*>(a.out);
        const int d = nb * 128 + threadIdx.x;                        // a column a thread
        for (int i = 0; i < nr; ++i) {
            if (!last_sh[i]) continue;                               // CTA-uniform
            if (!fenced) {
                fence_acq_gpu();
                fenced = true;
            }
            const int r = rows_sh[i] / slots;
            float acc1 = 0.f;
            for (int q = 0; q < slots; ++q) {
                const float w = a.wts[r * slots + q];
                if (w != 0.f) acc1 = fmaf(w, __ldcg(a.y + ((size_t)r * slots + q) * N + d), acc1);
            }
            store_out(out + (size_t)r * N + d, acc1);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            __syncthreads();
            if ((reinterpret_cast<uintptr_t>(a.y) & 127u) == 0u) {
                for (int ci = threadIdx.x; ci < 4 * slots; ci += W * 32) {
                    const int q = ci >> 2, cl = ci & 3;
                    const int eq = a.pick[r * slots + q];
                    if (eq >= 0 && eq < a.E) {
                        const float* yp = a.y + ((size_t)r * slots + q) * N + nb * 128 + cl * 32;
                        asm volatile("discard.global.L2 [%0], 128;" :: "l"(yp) : "memory");
                    }
                }
            }
#endif
        }
    }
}

}  // namespace dsv41_x3ld_epi

// Instances the binding names (extern "C"): NT 8, PD 1 / 2, x3ld's (lo, hi) ranges; gate/up, down fp32 / bf16 out.
#define DSV41_X3LD_EPI_ARGS                                                                                        \
    const half *X0, const half *X1, const int64_t *TP0, const int64_t *TP1, const int *K2_0, const int *K2_1,     \
        const int *uids, const int *ucount, const int *members, float *Z, int K, int N, int P, int SK, int maxm,  \
        int slots, const dsv41_x3ld_epi::Epi a
#define DSV41_X3LD_EPI_PASS X0, X1, TP0, TP1, K2_0, K2_1, uids, ucount, members, Z, K, N, P, SK, maxm, slots, a
#define DSV41_X3LD_EPI_INST(PD, LO, HI)                                                                             \
    extern "C" __global__ void __launch_bounds__(128, 3) dsv41_x3ld_epi_gu_##PD##_##LO##_##HI(DSV41_X3LD_EPI_ARGS) { \
        dsv41_x3ld_epi::epi_body<2, 8, PD, LO, HI, 0, float>(DSV41_X3LD_EPI_PASS);                               \
    }                                                                                                              \
    extern "C" __global__ void __launch_bounds__(128, 3) dsv41_x3ld_epi_dn_##PD##_##LO##_##HI(DSV41_X3LD_EPI_ARGS) { \
        dsv41_x3ld_epi::epi_body<2, 8, PD, LO, HI, 1, float>(DSV41_X3LD_EPI_PASS);                               \
    }                                                                                                              \
    extern "C" __global__ void __launch_bounds__(128, 3) dsv41_x3ld_epi_dnb_##PD##_##LO##_##HI(DSV41_X3LD_EPI_ARGS) { \
        dsv41_x3ld_epi::epi_body<2, 8, PD, LO, HI, 1, __nv_bfloat16>(DSV41_X3LD_EPI_PASS);                       \
    }
DSV41_X3LD_EPI_INST(1, 8, 8)
DSV41_X3LD_EPI_INST(1, 2, 10)
DSV41_X3LD_EPI_INST(1, 2, 12)
DSV41_X3LD_EPI_INST(2, 8, 8)
DSV41_X3LD_EPI_INST(2, 2, 10)
DSV41_X3LD_EPI_INST(2, 2, 12)

// TF_DSV41_X3LD_EPI_GU_WIDE=1: gate/up's WIDE form at the same settings.
#define DSV41_X3LD_EPI_WIDE(PD, LO, HI)                                                                             \
    extern "C" __global__ void __launch_bounds__(128, 3) dsv41_x3ld_epi_guw_##PD##_##LO##_##HI(DSV41_X3LD_EPI_ARGS) { \
        dsv41_x3ld_epi::epi_body<2, 8, PD, LO, HI, 0, float, true>(DSV41_X3LD_EPI_PASS);                         \
    }
DSV41_X3LD_EPI_WIDE(1, 8, 8)
DSV41_X3LD_EPI_WIDE(1, 2, 10)
DSV41_X3LD_EPI_WIDE(1, 2, 12)
DSV41_X3LD_EPI_WIDE(2, 8, 8)
DSV41_X3LD_EPI_WIDE(2, 2, 10)
DSV41_X3LD_EPI_WIDE(2, 2, 12)

// TF_DSV41_X3LD_EPI_GU_FILL=<column blocks>: the WIDE form, two tiles ahead, that also fetches the down launch's start.
#define DSV41_X3LD_EPI_FILL(LO, HI)                                                                                 \
    extern "C" __global__ void __launch_bounds__(128, 3) dsv41_x3ld_epi_guf_2_##LO##_##HI(                        \
        DSV41_X3LD_EPI_ARGS, const dsv41_x3ld_epi::Fill f) {                                                      \
        dsv41_x3ld_epi::epi_body<2, 8, 2, LO, HI, 0, float, true, true>(DSV41_X3LD_EPI_PASS, &f);                \
    }
DSV41_X3LD_EPI_FILL(8, 8)
DSV41_X3LD_EPI_FILL(2, 10)
DSV41_X3LD_EPI_FILL(2, 12)
