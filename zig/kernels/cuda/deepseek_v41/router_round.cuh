// router_gemv.cu's kernel for a writing round of 9 to 16 rows (TF_DSV41_ROUTER_ROUND), inside namespace dsv41_rg: narrow_kernel's bytes, sooner.
#pragma once
// From 9 rows on narrow_kernel runs blocks of 2 warps that read x through the L1 for every sum, and its last block picks all rows'
// experts with 2 warps. Here one row tile holds the whole round (a.R <= 2 RW) and a block has 16 warps for 8 experts: two row halves
// of RW rows read the same gate row, the second from the L1. x is staged in shared memory a chunk ahead, RG rows' chains run side by
// side, and 16 warps pick 16 rows' experts in one pass. Every logit keeps its 32 chains, their order and the butterfly, so its bytes.
// For fused rounds only: a.select and a.group set, so a.lg takes sqrt(softplus(logit)) as narrow_kernel leaves it there.
// the gate through the L1, since both row halves read it; it is the first to leave the L2
__device__ __forceinline__ uint4 ld_gate(const uint4* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint4 r;
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
    return r;
#else
    (void)pol;
    return __ldg(p);
#endif
}

template <int RW, int RG>
__global__ void __launch_bounds__(512) round_kernel(const Args a) {
    constexpr int NW = 16, WR = 2, RT = WR * RW, T = NW * 32, PD = 4, XU = RT * CK / 8, XT = (XU + T - 1) / T;
    union Smem { uint16_t xsh[2][RT][CK]; int tail_sh[GROUP_INTS + NW]; };
    __shared__ __align__(16) Smem smem;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, r0 = blockIdx.y * RT, nr = min(RT, a.R - r0), rw = warp % WR * RW, e = blockIdx.x * (NW / WR) + warp / WR;
    const bool live = e < a.E;
    const uint16_t* wrow = a.w + (size_t)(live ? e : 0) * D + (size_t)lane * 8;
    const uint64_t pol = tf_common::ld_nc_evict_pol();
    float bias_warm = 0.0f;
    if (lane == 0 && live) bias_warm = __ldg(a.bias + e);
    auto wload = [&](int j, uint4& d) { d = live ? ld_gate(reinterpret_cast<const uint4*>(wrow + (size_t)j * 256), pol) : make_uint4(0u, 0u, 0u, 0u); };
    auto xload = [&](int c, uint4 (&xr)[XT]) {
#pragma unroll
        for (int q = 0; q < XT; ++q) {
            const int u = tid + T * q, row = u / (CK / 8), col = (u % (CK / 8)) * 8;
            xr[q] = make_uint4(0u, 0u, 0u, 0u);
            if (u < XU && row < nr) xr[q] = __ldg(reinterpret_cast<const uint4*>(a.x + (size_t)(r0 + row) * a.xs + c * CK + col));
        }
    };
    auto xstore = [&](int b, const uint4 (&xr)[XT]) {
#pragma unroll
        for (int q = 0; q < XT; ++q) {
            const int u = tid + T * q;
            if (u < XU) *reinterpret_cast<uint4*>(&smem.xsh[b][u / (CK / 8)][(u % (CK / 8)) * 8]) = xr[q];
        }
    };
    uint4 wr[PD], xr[XT], xq[XT];
#pragma unroll
    for (int j = 0; j < PD; ++j) wload(j, wr[j]);
    float acc[RW];
#pragma unroll
    for (int r = 0; r < RW; ++r) acc[r] = 0.0f;
    xload(0, xr); xload(1, xq); xstore(0, xr); xstore(1, xq);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NV; ++j) {
        const int c = j / JC, jj = j % JC;
        if (jj == 0 && c + 2 < NC) xload(c + 2, xr);
        float wf[8];
        widen8(wr[j % PD], wf);
        if (j + PD < NV) wload(j + PD, wr[j % PD]);
#pragma unroll
        for (int g = 0; g < RW; g += RG) {
            uint4 xg[RG];
#pragma unroll
            for (int r = 0; r < RG; ++r) xg[r] = *reinterpret_cast<const uint4*>(&smem.xsh[c & 1][rw + g + r][(jj * 32 + lane) * 8]);
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int r = 0; r < RG; ++r) {
                    const uint32_t q = i < 2 ? xg[r].x : i < 4 ? xg[r].y : i < 6 ? xg[r].z : xg[r].w;
                    acc[g + r] = __fmaf_rn(__uint_as_float(i & 1 ? q & 0xffff0000u : q << 16), wf[i], acc[g + r]);
                }
        }
        if (jj == JC - 1 && c + 1 < NC) {
            __syncthreads();
            if (c + 2 < NC) xstore(c & 1, xr);
        }
    }
#pragma unroll
    for (int r = 0; r < RW; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == r && rw + r < nr && live) a.lg[(size_t)(r0 + rw + r) * a.E + e] = __fsqrt_rn(softplus(v));
    }
    tail<NW, true, true>(a, r0, nr, tid, smem.tail_sh);
    (void)bias_warm;
}
