// router_gemv.cu's narrow_kernel (0113: L2 evict_first register-ring + shx2 + parallel softplus), inside namespace dsv41_rg
#pragma once
// x through L1 (ld.global.nc), volatile so it stays in the step loop (a plain __ldg was hoisted, spilling registers)
__device__ __forceinline__ uint4 ldg_keep(const uint16_t* p) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Narrow kernel (rows <= 16): bit-exact to gemv_kernel; streaming gate via L2::evict_first, no 20KB wsh SMEM bottleneck.
// RT >= 4 && NW >= 4 stages x in double-buffered shared memory (shx2); smaller tiles stream x via L1 directly.
// When a.select && a.group (fused decode MoE where a.lg is internal scratch), computes s=sqrt(softplus(v)) in parallel.
template <int RT, int NW>
__global__ void __launch_bounds__(NW * 32) narrow_kernel(const Args a) {
    constexpr int T = NW * 32;
    constexpr int PD = 4;
    constexpr bool USE_SHX = (RT >= 4 && NW >= 4);
    union Smem {
        uint16_t xsh[USE_SHX ? 2 : 1][USE_SHX ? RT : 1][USE_SHX ? CK : 1];
        int tail_sh[GROUP_INTS];
    };
    __shared__ __align__(16) Smem smem;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int r0 = blockIdx.y * RT;
    const int nr = min(RT, a.R - r0);
    const int e = blockIdx.x * NW + warp;
    const bool live = e < a.E;
    const uint16_t* wrow = a.w + (size_t)(live ? e : 0) * D + (size_t)lane * 8;
    const uint64_t ev_pol = tf_common::ld_nc_evict_pol();

    // Pre-warm a.bias[e] into L2 while streaming weights so the serial tail never stalls on cold bias DRAM reads.
    float bias_warm = 0.0f;
    if (a.select && lane == 0 && live) bias_warm = __ldg(a.bias + e);

    uint4 wr[PD];
    auto wload = [&](int j, uint4& dst) {
        if (live) dst = tf_common::ld_nc_evict(reinterpret_cast<const uint4*>(wrow + (size_t)j * 256), ev_pol);
        else dst = make_uint4(0u, 0u, 0u, 0u);
    };
#pragma unroll
    for (int j = 0; j < PD; ++j) wload(j, wr[j]);

    float acc[RT];
#pragma unroll
    for (int r = 0; r < RT; ++r) acc[r] = 0.0f;

    if constexpr (USE_SHX) {
        constexpr int XU = RT * (CK / 8);
        auto load_xchunk = [&](int c, int buf) {
            for (int u = tid; u < XU; u += T) {
                const int row = u >> 6, col8 = u & 63;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (row < nr) v = __ldg(reinterpret_cast<const uint4*>(a.x + (size_t)(r0 + row) * a.xs + c * CK + col8 * 8));
                *reinterpret_cast<uint4*>(&smem.xsh[buf][row][col8 * 8]) = v;
            }
        };
        load_xchunk(0, 0);
        __syncthreads();
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c + 1 < NC) load_xchunk(c + 1, (c + 1) & 1);
#pragma unroll
            for (int jj = 0; jj < JC; ++jj) {
                const int j = c * JC + jj;
                float wf[8];
                widen8(wr[j % PD], wf);
                if (j + PD < NV) wload(j + PD, wr[j % PD]);
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    float xf[8];
                    widen8(*reinterpret_cast<const uint4*>(&smem.xsh[c & 1][r][(jj * 32 + lane) * 8]), xf);
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[r] = __fmaf_rn(xf[i], wf[i], acc[r]);
                }
            }
            if (c + 1 < NC) __syncthreads();
        }
    } else {
#pragma unroll
        for (int j = 0; j < NV; ++j) {
            float wf[8];
            widen8(wr[j % PD], wf);
            if (j + PD < NV) wload(j + PD, wr[j % PD]);
#pragma unroll
            for (int r = 0; r < RT; ++r) {
                if (live && r < nr) {
                    const uint4 xv = ldg_keep(a.x + (size_t)(r0 + r) * a.xs + (size_t)(j * 32 + lane) * 8);
                    float xf[8];
                    widen8(xv, xf);
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[r] = __fmaf_rn(xf[i], wf[i], acc[r]);
                }
            }
        }
    }

    const bool pre_s = (a.select != 0 && a.group != 0);
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        float v = acc[r];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == r && r < nr && live) {
            if (pre_s) v = __fsqrt_rn(softplus(v));
            a.lg[(size_t)(r0 + r) * a.E + e] = v;
        }
    }
    if (a.select) {
        if (pre_s) tail<NW, true, true>(a, r0, nr, tid, smem.tail_sh);
        else tail<NW, true, false>(a, r0, nr, tid, smem.tail_sh);
    }
    (void)bias_warm;
}
