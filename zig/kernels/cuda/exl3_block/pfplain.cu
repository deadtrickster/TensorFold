// TF_DSV41_PF_DENSE_PLAIN: a prompt's dense products with plain 8-bit copies of the weights (image dsv41_pfplain; kernels_pfplain.zig).
// A copy is the EXL3 matrix with its two rotations multiplied in, W = diag(suh) H Wq H diag(svh) / 128, rounded to e4m3 under one
// scale a column. Products then rotate nothing: the input is rounded to e4m3 under one scale a row, as in pfdense.cuh's 8-bit path.
// The multiply (stages, barriers, the k order of a tile) is pfdense.cuh's pfd_fp8_body, the copy lying as that kernel decodes it.
#include "pfdense.cuh"

namespace dsv41_pfplain {

using namespace tf_exl3;
using dsv41_pfd::OUT_F16;
using dsv41_pfd::OUT_BF16;
using dsv41_pfd::OUT_F32;

struct Args {
    const uint8_t* x8;       // [M, K] e4m3, each 16 bytes in pfd_quant_e4m3_body's order
    const float* xsc;        // [M]
    const uint8_t* w8;       // [N / 128, K / 16, 8, 32, 8] e4m3: block of 128 columns, k tile, column tile, lane, its 8 values
    const float* cs;         // [N]
    void* out;               // [M, N] of out_type, rows o_stride elements apart
    long long o_stride;
    int M, K, N, group, out_type;
};

constexpr float E4M3_MAX = 448.0f;
constexpr int TILE_BYTES = 256;                    // 16 x 16 values
constexpr int KT_BYTES = 8 * TILE_BYTES;           // a k tile over 128 columns

__device__ __forceinline__ uint32_t to_e4m3x4(float a, float b, float c, float d) {
    return (uint32_t)__nv_cvt_float_to_fp8(a, __NV_SATFINITE, __NV_E4M3) |
           ((uint32_t)__nv_cvt_float_to_fp8(b, __NV_SATFINITE, __NV_E4M3) << 8) |
           ((uint32_t)__nv_cvt_float_to_fp8(c, __NV_SATFINITE, __NV_E4M3) << 16) |
           ((uint32_t)__nv_cvt_float_to_fp8(d, __NV_SATFINITE, __NV_E4M3) << 24);
}

__device__ __forceinline__ void half4(const half* p, float (&v)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&u.x)), b = __half22float2(*reinterpret_cast<const half2*>(&u.y));
    v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
}

// Four values of a row of x (F16, BF16, F32 as rot_in's dtypes: 0, 1, 2).
__device__ __forceinline__ void load4(const void* x, int dt, size_t at, float (&v)[4]) {
    if (dt == 1) {
        const uint2 u = *reinterpret_cast<const uint2*>(static_cast<const __nv_bfloat16*>(x) + at);
        const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.x));
        const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u.y));
        v[0] = a.x; v[1] = a.y; v[2] = b.x; v[3] = b.y;
    } else if (dt == 0) {
        half4(static_cast<const half*>(x) + at, v);
    } else {
        const float4 u = *reinterpret_cast<const float4*>(static_cast<const float*>(x) + at);
        v[0] = u.x; v[1] = u.y; v[2] = u.z; v[3] = u.w;
    }
}

}  // namespace dsv41_pfplain

// Wq [K, N] fp16 -> W [K, N] fp32 with both rotations and scales in; one block of 128 x 128 a CTA, grid (K / 128, N / 128).
extern "C" __global__ void __launch_bounds__(256) tf_dsv41_pfplain_rot(const half* __restrict__ wq, const half* __restrict__ suh,
                                                                       const half* __restrict__ svh, float* __restrict__ w, int N) {
    using namespace dsv41_pfplain;
    extern __shared__ __align__(16) float sm[][128];   // 65,536 bytes, given at the launch: past the 48 KB a kernel may declare
    const int k0 = blockIdx.x * 128, n0 = blockIdx.y * 128, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int r = warp; r < 128; r += 8) {          // along the columns: a row of the block
        float v[4], sv[4];
        half4(wq + (size_t)(k0 + r) * N + n0 + 4 * lane, v);
        half4(svh + n0 + 4 * lane, sv);
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) sm[r][4 * lane + j] = v[j] * HAD_SCALE * sv[j];
    }
    __syncthreads();
    float su[4];
    half4(suh + k0 + 4 * lane, su);
    for (int c = warp; c < 128; c += 8) {          // along k: a column of the block
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = sm[4 * lane + j][c];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) w[(size_t)(k0 + 4 * lane + j) * N + n0 + c] = v[j] * HAD_SCALE * su[j];
    }
}

// The scale of each column of W: its largest value on 448, then the best of eight steps up inside one factor of two (sum of squared
// errors, the lower step on a tie). A larger scale cuts nothing off. One block of 128 columns a CTA.
extern "C" __global__ void __launch_bounds__(256) tf_dsv41_pfplain_scale(const float* __restrict__ w, float* __restrict__ cs, int K, int N) {
    using namespace dsv41_pfplain;
    __shared__ __align__(16) float4 sm[8][32];
    __shared__ __align__(16) float4 er[8][8][32];
    const int n0 = blockIdx.x * 128, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, col = n0 + 4 * lane;
    float m[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = warp; k < K; k += 8) {
        const float4 v = *reinterpret_cast<const float4*>(w + (size_t)k * N + col);
        m[0] = fmaxf(m[0], fabsf(v.x)); m[1] = fmaxf(m[1], fabsf(v.y)); m[2] = fmaxf(m[2], fabsf(v.z)); m[3] = fmaxf(m[3], fabsf(v.w));
    }
    sm[warp][lane] = make_float4(m[0], m[1], m[2], m[3]);
    __syncthreads();
    for (int i = 0; i < 8; ++i) {
        const float4 v = sm[i][lane];
        m[0] = fmaxf(m[0], v.x); m[1] = fmaxf(m[1], v.y); m[2] = fmaxf(m[2], v.z); m[3] = fmaxf(m[3], v.w);
    }
    // 2^(i / 8)
    const float step[8] = {1.0f, 1.0905077f, 1.1892071f, 1.2968396f, 1.4142136f, 1.5422108f, 1.6817929f, 1.8340081f};
    float base[4], sum[8][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) base[j] = fmaxf(m[j], 1e-30f) / E4M3_MAX;
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[i][j] = 0.0f;
    for (int k = warp; k < K; k += 8) {
        const float4 u = *reinterpret_cast<const float4*>(w + (size_t)k * N + col);
        const float v[4] = {u.x / base[0], u.y / base[1], u.z / base[2], u.w / base[3]};
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float s = step[i], q = __half2float(__nv_cvt_fp8_to_halfraw(__nv_cvt_float_to_fp8(v[j] / s, __NV_SATFINITE, __NV_E4M3), __NV_E4M3));
                const float d = q * s - v[j];
                sum[i][j] += d * d;
            }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) er[warp][i][lane] = make_float4(sum[i][0], sum[i][1], sum[i][2], sum[i][3]);
    __syncthreads();
    if (warp != 0) return;
    float best[4], got[4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float t[4] = {0.f, 0.f, 0.f, 0.f};
        for (int p = 0; p < 8; ++p) {
            const float4 v = er[p][i][lane];
            t[0] += v.x; t[1] += v.y; t[2] += v.z; t[3] += v.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (i == 0 || t[j] < best[j]) { best[j] = t[j]; got[j] = base[j] * step[i]; }
    }
    *reinterpret_cast<float4*>(cs + col) = make_float4(got[0], got[1], got[2], got[3]);
}

// W [K, N] fp32 under its columns' scales -> the copy; one k tile over 128 columns a CTA, a warp a tile, grid (K / 16, N / 128).
extern "C" __global__ void __launch_bounds__(256) tf_dsv41_pfplain_pack(const float* __restrict__ w, const float* __restrict__ cs,
                                                                        uint8_t* __restrict__ w8, int K, int N) {
    using namespace dsv41_pfplain;
    const int kt = blockIdx.x, nb = blockIdx.y, tile = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = nb * 128 + tile * 16 + value_col(lane, j);
        v[j] = w[(size_t)(kt * 16 + value_row(lane, j)) * N + col] / cs[col];
    }
    const uint2 f = make_uint2(to_e4m3x4(v[0], v[1], v[2], v[3]), to_e4m3x4(v[4], v[5], v[6], v[7]));
    *reinterpret_cast<uint2*>(w8 + ((size_t)nb * (K / 16) + kt) * KT_BYTES + tile * TILE_BYTES + lane * 8) = f;
}

// x [M, K] (F16, BF16 or F32) -> x8 and a scale a row: pfd_quant_e4m3_body for rows that are not rotated. A CTA a row.
extern "C" __global__ void __launch_bounds__(256) tf_dsv41_pfplain_quant(const void* __restrict__ x, int dt, uint8_t* __restrict__ x8,
                                                                         float* __restrict__ xsc, int M, int K) {
    using namespace dsv41_pfplain;
    const int row = blockIdx.x;
    if (row >= M) return;
    __shared__ float sm[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const size_t at = (size_t)row * K;
    float amax = 0.0f;
    for (int col = threadIdx.x * 4; col < K; col += 256 * 4) {
        float v[4];
        load4(x, dt, at + col, v);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, sm[i]);
    const float sc = fmaxf(amax, 1e-30f) / E4M3_MAX, inv = 1.0f / sc;
    if (threadIdx.x == 0) xsc[row] = sc;
    const int q = lane & 3, base = lane & ~3;
    for (int col = threadIdx.x * 4; col < K; col += 256 * 4) {
        float v[4];
        load4(x, dt, at + col, v);
        const uint32_t p = to_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
        const uint32_t pa = __shfl_sync(0xffffffffu, p, base | (q >> 1));
        const uint32_t pb = __shfl_sync(0xffffffffu, p, base | ((q >> 1) + 2));
        *reinterpret_cast<uint32_t*>(x8 + at + col) = (q & 1) ? __byte_perm(pa, pb, 0x7632) : __byte_perm(pa, pb, 0x5410);
    }
}

namespace dsv41_pfplain {

// out [M, N] = (x8 * xsc) @ (w8 * cs). BM rows by BN columns a CTA, a warp 32 rows by 64 columns, 64 k a stage, NST stages of
// shared memory. A row's sums are one chain in ascending k: no tile, group or neighbour row changes its bytes.
template <int BM, int BN, int NST>
__device__ __forceinline__ void multiply(const Args& a) {
    constexpr int WM = BM / 32, WN = BN / 64, NW = WM * WN, THREADS = NW * 32, MT = 2, NT = 4, NC = BN / 128;
    constexpr int K_STEP = 64, CPR = K_STEP / 16, KTS = K_STEP / 16;
    constexpr int A_BYTES = BM * K_STEP, W_BLOCK = KTS * KT_BYTES, W_BYTES = NC * W_BLOCK, STAGE = A_BYTES + W_BYTES;
    extern __shared__ __align__(128) unsigned char smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wm = warp / WN, wn = warp % WN;
    const int M = a.M, K = a.K, NB = a.N / BN, S = K / K_STEP;
    const int pid = blockIdx.x, nm = (M + BM - 1) / BM, per = a.group * NB, first = (pid / per) * a.group;
    const int rows = min(nm - first, a.group), pm = first + (pid % per) % rows, pn = (pid % per) / rows, m0 = pm * BM;

    constexpr int A_ITERS = BM * CPR / THREADS, W_ITERS = W_BYTES / 16 / THREADS;
    static_assert(A_ITERS >= 1 && W_ITERS >= 1, "whole copies a thread");
    const uint8_t *a_src[A_ITERS], *w_src[W_ITERS];
    uint32_t a_dst[A_ITERS];
    bool a_ok[A_ITERS];
#pragma unroll
    for (int u = 0; u < A_ITERS; ++u) {
        const int i = threadIdx.x + u * THREADS, r = i / CPR, c = i % CPR;
        a_ok[u] = m0 + r < M;
        a_src[u] = a.x8 + (size_t)(a_ok[u] ? m0 + r : 0) * K + c * 16;
        a_dst[u] = (uint32_t)(r * K_STEP + (c ^ ((r >> 1) & 3)) * 16);
    }
    const size_t block = (size_t)(K / 16) * KT_BYTES;
#pragma unroll
    for (int u = 0; u < W_ITERS; ++u) {
        const int i = (threadIdx.x + u * THREADS) * 16;
        w_src[u] = a.w8 + (size_t)(pn * NC + i / W_BLOCK) * block + i % W_BLOCK;
    }
    auto load = [&](int s) {
        unsigned char* p = smem + (s % NST) * STAGE;
#pragma unroll
        for (int u = 0; u < A_ITERS; ++u) tf_common::cp16z(p + a_dst[u], a_src[u] + s * K_STEP, a_ok[u]);
#pragma unroll
        for (int u = 0; u < W_ITERS; ++u) tf_common::cp16(p + A_BYTES + (threadIdx.x + u * THREADS) * 16, w_src[u] + (size_t)s * W_BLOCK);
    };

    float acc[MT][2 * NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 2 * NT; ++j)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][j][c] = 0.f;
#pragma unroll
    for (int s = 0; s < NST - 1; ++s) {
        if (s < S) load(s);
        tf_common::cp_commit();
    }
    // this warp's columns: block wn / 2 of the CTA's, column tiles 4 (wn & 1) and on
    const int w_at = A_BYTES + (wn >> 1) * W_BLOCK + ((wn & 1) * NT * 32 + lane) * 8;
#pragma unroll 1
    for (int s = 0; s < S; ++s) {
        tf_common::cp_wait<NST - 2>();
        __syncthreads();
        if (s + NST - 1 < S) load(s + NST - 1);
        tf_common::cp_commit();
        const unsigned char* p = smem + (s % NST) * STAGE;
#pragma unroll
        for (int kq = 0; kq < 2; ++kq) {
            uint32_t af[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r = (wm * MT + mt) * 16 + (lane & 15), c = 2 * kq + (lane >> 4);
                qmm_frag::ldmatrix4(af[mt], p + r * K_STEP + (c ^ ((r >> 1) & 3)) * 16);
            }
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const uint2 b0 = *reinterpret_cast<const uint2*>(p + w_at + 2 * kq * KT_BYTES + nt * TILE_BYTES);
                const uint2 b1 = *reinterpret_cast<const uint2*>(p + w_at + (2 * kq + 1) * KT_BYTES + nt * TILE_BYTES);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    dsv41_pfd::pfd_mma16832_e4m3(acc[mt][2 * nt], af[mt], b0.x, b1.x);
                    dsv41_pfd::pfd_mma16832_e4m3(acc[mt][2 * nt + 1], af[mt], b0.y, b1.y);
                }
            }
        }
    }
    tf_common::cp_wait<0>();
    __syncthreads();

    constexpr int ES = BN + 4;
    float* E = reinterpret_cast<float*>(smem);
    float4 cs[NC];
#pragma unroll
    for (int b = 0; b < NC; ++b) cs[b] = *reinterpret_cast<const float4*>(a.cs + pn * BN + b * 128 + 4 * lane);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt > 0) __syncthreads();
        const int g = lane >> 2, t = lane & 3;
#pragma unroll
        for (int j = 0; j < 2 * NT; ++j) {
            const int col = wn * 64 + 8 * j + 2 * t, r0 = wm * 16 + g;
            *reinterpret_cast<float2*>(E + r0 * ES + col) = make_float2(acc[mt][j][0], acc[mt][j][1]);
            *reinterpret_cast<float2*>(E + (r0 + 8) * ES + col) = make_float2(acc[mt][j][2], acc[mt][j][3]);
        }
        __syncthreads();
        for (int rr = warp; rr < WM * 16; rr += NW) {
            const long long row = m0 + ((rr >> 4) * MT + mt) * 16 + (rr & 15);
            if (row >= M) continue;
            const float s = a.xsc[row];
#pragma unroll
            for (int b = 0; b < NC; ++b) {
                const float4 e = *reinterpret_cast<const float4*>(E + rr * ES + b * 128 + 4 * lane);
                const float v[4] = {e.x * (s * cs[b].x), e.y * (s * cs[b].y), e.z * (s * cs[b].z), e.w * (s * cs[b].w)};
                const long long at = row * a.o_stride + pn * BN + b * 128 + 4 * lane;
                if (a.out_type == OUT_F32) {
                    *reinterpret_cast<float4*>(static_cast<float*>(a.out) + at) = make_float4(v[0], v[1], v[2], v[3]);
                } else {
                    uint2 u;
                    if (a.out_type == OUT_BF16) {
                        const __nv_bfloat162 h0 = __floats2bfloat162_rn(v[0], v[1]), h1 = __floats2bfloat162_rn(v[2], v[3]);
                        u = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
                    } else {
                        const half2 h0 = __floats2half2_rn(v[0], v[1]), h1 = __floats2half2_rn(v[2], v[3]);
                        u = make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
                    }
                    *reinterpret_cast<uint2*>(static_cast<unsigned char*>(a.out) + at * 2) = u;
                }
            }
        }
    }
}

}  // namespace dsv41_pfplain

// Shared memory: the larger of NST stages and half a CTA's sums (kernels_pfplain.zig Tile.smem says the same).
extern "C" __global__ void __launch_bounds__(256, 2) tf_dsv41_pfplain_128x128(const dsv41_pfplain::Args a) { dsv41_pfplain::multiply<128, 128, 3>(a); }
extern "C" __global__ void __launch_bounds__(512, 1) tf_dsv41_pfplain_256x128(const dsv41_pfplain::Args a) { dsv41_pfplain::multiply<256, 128, 3>(a); }
extern "C" __global__ void __launch_bounds__(512, 1) tf_dsv41_pfplain_128x256(const dsv41_pfplain::Args a) { dsv41_pfplain::multiply<128, 256, 3>(a); }
