// Standalone sm_89+ / sm_121 FP8 E4M3 Tensor Core (QMMA.16832) x3gm routed-MoE prefill unit.

#define DSV41_X3GM_NO_INSTANCES
#include "x3gm.cu"

namespace dsv41_x3gm {

template <int OFF>
__device__ __forceinline__ uint32_t window(uint32_t mm) {
    if constexpr (OFF == 0) return mm & 0xffffu;
    else if constexpr (OFF == 8) return __byte_perm(mm, 0u, 0x4421);
    else if constexpr (OFF == 16) return mm >> 16;
    else return (mm >> OFF) & 0xffffu;
}

template <int K2, int G, int J>
__device__ __forceinline__ void windows32(uint32_t mm, uint32_t (&st)[8]) {
    if constexpr (J < Fmt<K2>::GV) {
        st[G * Fmt<K2>::GV + J] = window<Fmt<K2>::off(J)>(mm);
        windows32<K2, G, J + 1>(mm, st);
    }
}

template <int K2>
__device__ __forceinline__ void decode_a3(const uint32_t* tile, const LaneMap<K2>& m, uint32_t (&a)[4]) {
    constexpr int GV = Fmt<K2>::GV, NG = Fmt<K2>::NG, SPAN = Fmt<K2>::off(0) + 16;
    uint32_t st[8];
#pragma unroll
    for (int g = 0; g < NG; ++g) {
        const uint32_t whi = tile[m.hi[g]], wlo = tile[m.lo[g]];
        if constexpr (SPAN <= 32) {
            const uint32_t mm = __funnelshift_r(whi, wlo, m.sh[g]);
            if (g == 0) windows32<K2, 0, 0>(mm, st);
            else if (g == 1) windows32<K2, 1, 0>(mm, st);
        } else {
            const uint64_t mm = ((((uint64_t)wlo) << 32) | whi) >> m.sh[g];
#pragma unroll
            for (int j = 0; j < GV; ++j) st[g * GV + j] = (uint32_t)(mm >> Fmt<K2>::off(j)) & 0xffffu;
        }
    }
    a[0] = cb_pair<MUL1>(st[0], st[1]);
    a[1] = cb_pair<MUL1>(st[4], st[5]);
    a[2] = cb_pair<MUL1>(st[2], st[3]);
    a[3] = cb_pair<MUL1>(st[6], st[7]);
}

__device__ __forceinline__ int ld_relaxed(const int* p) {
    int v;
    asm volatile("ld.global.relaxed.gpu.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

}  // namespace dsv41_x3gm

#include "x3gm_fp8.cuh"
