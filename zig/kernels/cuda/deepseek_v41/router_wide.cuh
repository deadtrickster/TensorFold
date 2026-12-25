// router_gemv.cu's prompt kernel (TF_DSV41_ROUTER_WIDE), inside namespace dsv41_rg: gemv_kernel<16, 8, 2>'s bytes in half the time.
#pragma once
// A logit is 32 chains, one a lane: k = 256 j + 8 lane + i, j then i ascending, each step one fp32 FMA, then the xor
// butterfly. Which warp or block runs a chain moves no bit, so the tile and the order between chains are free:
//  - gemv_kernel runs one row's 8 dependent steps for 2 experts, then the next row's, and waits for each sum; here a
//    step of 2 rows x EW experts is launched before the next step of any;
//  - a value of x, widened once, serves EW sums, not 2;
//  - a block takes 16 rows x 4 EW experts, its warps 8 rows x EW experts: the two row halves read the same gate rows, the
//    second from the L1. A launch reads the gate and x from the L2 half as often or less.
constexpr int WIDE_RT = 16, WIDE_NW = 8;

template <int EW>
__global__ void __launch_bounds__(WIDE_NW * 32) wide_kernel(const Args a) {
    constexpr int RT = WIDE_RT, NW = WIDE_NW, WR = 2, RG = 2;  // RG rows' chains side by side
    constexpr int T = NW * 32, RW = RT / WR, NE = NW / WR * EW;
    static_assert(sizeof(uint16_t[2][RT][CK]) >= TAIL_INTS * sizeof(int), "the tail's picks fit the staged x");
    constexpr int XU = RT * CK / 8, XT = (XU + T - 1) / T;
    __shared__ __align__(16) uint16_t xsh[2][RT][CK];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wr = warp % WR;
    const int r0 = blockIdx.y * RT, nr = min(RT, a.R - r0), rw = wr * RW;
    const int e0 = blockIdx.x * NE + warp / WR * EW;
    const uint16_t* const wp = a.w + (size_t)e0 * D + (size_t)lane * 8;
    auto wload = [&](int j, uint4 (&dst)[EW]) {
#pragma unroll
        for (int e = 0; e < EW; ++e) {
            const uint4* p = reinterpret_cast<const uint4*>(wp + (size_t)e * D + (size_t)j * 256);
            dst[e] = e0 + e < a.E ? __ldg(p) : make_uint4(0u, 0u, 0u, 0u);
        }
    };
    auto xload = [&](int c, uint4 (&xr)[XT]) {
#pragma unroll
        for (int q = 0; q < XT; ++q) {
            const int u = tid + T * q, row = u / (CK / 8), col = (u % (CK / 8)) * 8;
            xr[q] = make_uint4(0u, 0u, 0u, 0u);
            if (u < XU && row < nr) xr[q] = __ldg(reinterpret_cast<const uint4*>(a.x + (size_t)(r0 + row) * a.xs + c * CK + col));
        }
    };
    auto xstore = [&](int buf, const uint4 (&xr)[XT]) {
#pragma unroll
        for (int q = 0; q < XT; ++q) {
            const int u = tid + T * q, row = u / (CK / 8), col = (u % (CK / 8)) * 8;
            if (u < XU) *reinterpret_cast<uint4*>(&xsh[buf][row][col]) = xr[q];
        }
    };
    float acc[EW][RW];
#pragma unroll
    for (int e = 0; e < EW; ++e)
#pragma unroll
        for (int r = 0; r < RW; ++r) acc[e][r] = 0.0f;
    uint4 ring[EW], xr[XT], xq[XT];
    wload(0, ring);
    xload(0, xr);
    xload(1, xq);
    xstore(0, xr);
    xstore(1, xq);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < NV; ++j) {
        const int c = j / JC, jj = j % JC;
        if (jj == 0 && c + 2 < NC) xload(c + 2, xr);
        float wf[EW][8];
#pragma unroll
        for (int e = 0; e < EW; ++e) widen8(ring[e], wf[e]);
        if (j + 1 < NV) wload(j + 1, ring);
#pragma unroll
        for (int g = 0; g < RW; g += RG) {
            uint4 xg[RG];
#pragma unroll
            for (int r = 0; r < RG; ++r) xg[r] = *reinterpret_cast<const uint4*>(&xsh[c & 1][rw + g + r][(jj * 32 + lane) * 8]);
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int r = 0; r < RG; ++r) {
                    const uint32_t q = i < 2 ? xg[r].x : i < 4 ? xg[r].y : i < 6 ? xg[r].z : xg[r].w;
                    const float xv = __uint_as_float(i & 1 ? q & 0xffff0000u : q << 16);
#pragma unroll
                    for (int e = 0; e < EW; ++e) acc[e][g + r] = __fmaf_rn(xv, wf[e][i], acc[e][g + r]);
                }
        }
        if (jj == JC - 1 && c + 1 < NC) {
            __syncthreads();                        // c read by all, c + 1 whole; c + 2 is whole at the next one
            if (c + 2 < NC) xstore(c & 1, xr);
        }
    }
#pragma unroll
    for (int e = 0; e < EW; ++e)
#pragma unroll
        for (int r = 0; r < RW; ++r) {
            float v = acc[e][r];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
            if (lane == r && rw + r < nr && e0 + e < a.E) a.lg[(size_t)(r0 + rw + r) * a.E + e0 + e] = v;
        }
    if (a.select) tail<NW, false>(a, r0, nr, tid, reinterpret_cast<int*>(&xsh[0][0][0]));
}
