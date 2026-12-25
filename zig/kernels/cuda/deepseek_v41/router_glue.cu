// Decode router glue, arithmetic of exl3/experts.cu (blob 8ce66ca83bce); -O3, fmad on, ftz off; R <= 64, K == 5120.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace dsv41_router_glue {
constexpr int THREADS = 1024;
constexpr int WARPS = THREADS / 32;
constexpr int MAX_E = 512;
constexpr int MAX_PICKS = 64 * 9;
constexpr float HAD_SCALE = 0.08838834764831845f;

__device__ __forceinline__ uint2 rg_ld_u2_evict_last(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
    uint2 r;
    asm volatile("ld.global.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
                 : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol) : "memory");
    return r;
#else
    return __ldg(reinterpret_cast<const uint2*>(p));
#endif
}

__device__ __forceinline__ uint2 rg_ld_u2_nc_evict_first(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
                 : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(pol));
    return r;
#else
    return __ldg(reinterpret_cast<const uint2*>(p));
#endif
}

__device__ __forceinline__ void rg_st_u2_evict_last(void* p, uint2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;\n"
                 :: "l"(p), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
#else
    *reinterpret_cast<uint2*>(p) = v;
#endif
}

// Verbatim arithmetic from tf_exl3_experts::fwht128 at the source above.
__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
    }
}

// Integer-equal to upstream group_kernel (histogram, id scan, earlier equal picks; duplicates past maxm truncated).
__device__ __forceinline__ void group_rows(const int* pick, int* uids, int* ucount,
                                          int* members, int R, int slots, int E, int maxm) {
    __shared__ int picks[MAX_PICKS], count[MAX_E], place[MAX_E], warp_tot[WARPS];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int n = R * slots;
    const int my_pick = (tid < n) ? pick[tid] : -1;
    if (tid < n) picks[tid] = my_pick;
    if (tid < E) count[tid] = 0;
    __syncthreads();
    if (my_pick >= 0 && my_pick < E) atomicAdd(count + my_pick, 1);
    __syncthreads();
    const int sh_e = E - 1;
    const int sh_used = (E > 0 && count[sh_e] > 0) ? 1 : 0;
    const int used = tid < sh_e && count[tid] > 0;
    int inc = used;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) warp_tot[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        const int v = warp_tot[lane];
        int s = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int x = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += x;
        }
        warp_tot[lane] = s - v;
        if (lane == 31) ucount[0] = s + sh_used;
    }
    __syncthreads();
    if (used) {
        const int p = sh_used + warp_tot[warp] + inc - used;
        uids[p] = tid;
        place[tid] = p;
    }
    if (tid == 0 && sh_used) {
        uids[0] = sh_e;
        place[sh_e] = 0;
    }
    __syncthreads();
    if (my_pick >= 0 && my_pick < E) {
        int rank = 0;
        for (int q = 0; q < tid; ++q) rank += picks[q] == my_pick;
        if (rank < maxm) {
            const uint32_t utid = static_cast<uint32_t>(tid), uslots = static_cast<uint32_t>(slots);
            const uint32_t r_idx = (uslots == 7u) ? (utid / 7u) : ((uslots == 4u) ? (utid >> 2) : (utid / uslots));
            const uint32_t s_idx = utid - r_idx * uslots;
            members[(size_t)place[my_pick] * maxm + rank] = static_cast<int>(r_idx * 32u + s_idx);
        }
    }
    if (tid < E && count[tid] > 0)
        for (int j = count[tid]; j < maxm; ++j) members[(size_t)place[tid] * maxm + j] = -1;
}
}  // namespace dsv41_router_glue

// One CTA, block 1024, no dynamic shared memory. Same argument order as group.
extern "C" __global__ void __launch_bounds__(1024) router_group(
    const int* pick, int* uids, int* ucount, int* members, int R, int slots, int E, int maxm) {
    dsv41_router_glue::group_rows(pick, uids, ucount, members, R, slots, E, maxm);
}

// 0114b: Paired gate/up rotation in router_group_rot:
// CTA 0 groups; CTAs >= 1 rotate BOTH suh0->out0 and suh1->out1 per warp (1 shared x & pick[p] load,
// 50% fewer rotation warps/CTAs, L2::evict_first on suh0/suh1, L2::evict_last on x and out0/out1).
// Accepts both grid.x = 1 + ceil(P * blocks / 32) and legacy 1 + ceil(2 * P * blocks / 32).
extern "C" __global__ void __launch_bounds__(1024) router_group_rot(
    const uint16_t* x, int x_stride, const int* pick, const half* suh0, const half* suh1,
    half* out0, half* out1, int* uids, int* ucount, int* members,
    int R, int K, int slots, int E, int maxm) {
    using namespace dsv41_router_glue;
    if (blockIdx.x == 0) {
        group_rows(pick, uids, ucount, members, R, slots, E, maxm);
        return;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const uint32_t ut = static_cast<uint32_t>(blockIdx.x - 1) * static_cast<uint32_t>(WARPS) + static_cast<uint32_t>(warp);
    const uint32_t uslots = static_cast<uint32_t>(slots);
    const uint32_t uP = static_cast<uint32_t>(R) * uslots;
    const uint32_t ublocks = static_cast<uint32_t>(K >> 7);
    if (ut >= uP * ublocks) return;

    const uint32_t blk = ut / uP;
    const uint32_t p = ut - blk * uP;
    const uint32_t row = (uslots == 7u) ? (p / 7u) : ((uslots == 4u) ? (p >> 2) : (p / uslots));
    const int col = static_cast<int>(blk) * 128 + 4 * lane;

    // Issue x (always in [0, R)) simultaneously with pick[p] to overlap both memory trips.
    const uint2 xv = rg_ld_u2_evict_last(x + (size_t)row * x_stride + col);
    const int e = pick[p];
    if (e < 0 || e >= E) return;

    const size_t suh_off = (size_t)e * K + col;
    const uint2 sv0 = rg_ld_u2_nc_evict_first(suh0 + suh_off);
    const uint2 sv1 = rg_ld_u2_nc_evict_first(suh1 + suh_off);

    float xf[4];
    xf[0] = __uint_as_float(xv.x << 16);
    xf[1] = __uint_as_float(xv.x & 0xffff0000u);
    xf[2] = __uint_as_float(xv.y << 16);
    xf[3] = __uint_as_float(xv.y & 0xffff0000u);

    const size_t out_off = (size_t)p * K + col;
    {
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv0.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv0.y));
        float v[4] = { xf[0] * s0.x, xf[1] * s0.y, xf[2] * s1.x, xf[3] * s1.y };
        fwht128(v, lane);
        const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
        const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
        uint2 ov;
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        rg_st_u2_evict_last(out0 + out_off, ov);
    }
    {
        const float2 s0 = __half22float2(*reinterpret_cast<const half2*>(&sv1.x));
        const float2 s1 = __half22float2(*reinterpret_cast<const half2*>(&sv1.y));
        float v[4] = { xf[0] * s0.x, xf[1] * s0.y, xf[2] * s1.x, xf[3] * s1.y };
        fwht128(v, lane);
        const half2 o0 = __floats2half2_rn(v[0] * HAD_SCALE, v[1] * HAD_SCALE);
        const half2 o1 = __floats2half2_rn(v[2] * HAD_SCALE, v[3] * HAD_SCALE);
        uint2 ov;
        ov.x = *reinterpret_cast<const uint32_t*>(&o0);
        ov.y = *reinterpret_cast<const uint32_t*>(&o1);
        rg_st_u2_evict_last(out1 + out_off, ov);
    }
}
