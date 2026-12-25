#pragma once
// The drafter's head in two steps (0311, TF_DSV41_DS_HEAD2): a 2-bit copy read whole, then the best few words of every stretch read again with 4 more bits a weight.
// Guesses only: a guess is kept only where it equals the model's own choice, so nothing here can change a reply.
// Rows of the copy are words, columns the 5,120 rotated inputs of the EXL3 head (rot_in's xh), in groups of 64:
//   code [V/16][K/256] of 1,088 bytes, sixteen words side by side: [16][4][4] u32 (word, lane l, group g of four), then [16][4] u8 their steps
//     weight c of a group sits in lane (c >> 2) & 3, bits 8 (c & 3) + 2 (c >> 4), value (t - 1.5) * step; a step is 2^(s / 16 - 16) read as float bits (s << 19), sixteen an octave
//   rest [V][K/256][4][4] u64: the same sixteen weights as the code word beside it, nibble 4 (c >> 4) + (c & 3), value (n - 7.5) * fine
//   fine [V][K/64] u8
#include <cstdint>
#include <cuda_fp16.h>

#include "exl3_decode.cuh"

namespace {

__device__ __forceinline__ float step_of(uint32_t s) { return __uint_as_float((s << 19) + (111u << 23)); }
// a word's 64 bytes of code for 256 inputs (k of 20), and their four steps
constexpr size_t PIECE = 1088, TILE = 20 * PIECE;
__device__ __forceinline__ const uint8_t* piece(const uint8_t* code, int word, int k) { return code + (size_t)(word >> 4) * TILE + (size_t)k * PIECE; }
__device__ __forceinline__ float f16_at(uint32_t w, int h) { return __half2float(__ushort_as_half((unsigned short)(h ? w >> 16 : w & 0xffffu))); }

// sums of the 16 x 8 products over 32 columns: a unsigned codes, b signed inputs
__device__ __forceinline__ void mma_u8s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

}  // namespace

// out [M, V] = the 2-bit copy times the rows of xh rounded to 8 bits a group. Every block reads and rounds the rows once, then its warps take tiles of 16 words.
template <int P>
__device__ __forceinline__ void scan_body(const half* __restrict__ xh, const uint8_t* __restrict__ code, float* __restrict__ out, long long ld, int M, int V) {
    constexpr int K = 5120, G = K / 64, WARPS = 8, R = 8 * P, AHEAD = 1;  // pieces asked for before they are used
    extern __shared__ __align__(16) uint32_t dyn[];     // the host gives R * G * 72 bytes: 45 KiB for 8 rows, 90 for 16 (an opt-in over 48)
    auto& q = *reinterpret_cast<uint32_t (*)[R][G][4][4]>(dyn);            // row, group, lane, quarter
    auto& xs = *reinterpret_cast<float2 (*)[G][R]>(dyn + (size_t)R * G * 16);  // step of the row's group; minus 1.5 times the sum of its codes times that step
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    // 16 lanes a group: lane l holds inputs 4 l .. 4 l + 3
    for (int i = tid >> 4; i < R * G; i += WARPS * 2) {
        const int g = i % G, r = i / G, l = tid & 15;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        if (r < M) {
            const uint2 u = *reinterpret_cast<const uint2*>(xh + (size_t)r * K + g * 64 + 4 * l);
            v[0] = f16_at(u.x, 0); v[1] = f16_at(u.x, 1); v[2] = f16_at(u.y, 0); v[3] = f16_at(u.y, 1);
        }
        float top = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, o));
        const float st = fmaxf(top, 1e-12f) * (1.f / 127.f), inv = 1.f / st;
        int sum = 0;
        uint32_t w = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int z = max(-127, min(127, __float2int_rn(v[j] * inv)));
            sum += z;
            w |= (uint32_t)(z & 255) << (8 * j);
        }
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        q[r][g][l & 3][l >> 2] = w;
        if (l == 0) xs[g][r] = make_float2(st, -1.5f * (float)sum * st);
    }
    __syncthreads();

    const int w8 = lane >> 2, l4 = lane & 3;
    for (int tile = blockIdx.x * WARPS + warp; tile * 16 < V; tile += gridDim.x * WARPS) {
        const uint8_t* at = piece(code, tile * 16, 0);  // whole tiles: the copy ends on one
        auto part = [&](int k, uint4& ca, uint4& cb, uint32_t& sa, uint32_t& sb) {
            const uint8_t* p = at + (size_t)k * PIECE;
            ca = *reinterpret_cast<const uint4*>(p + 64 * w8 + 16 * l4);
            cb = *reinterpret_cast<const uint4*>(p + 64 * (w8 + 8) + 16 * l4);
            sa = reinterpret_cast<const uint32_t*>(p + 1024)[w8];
            sb = reinterpret_cast<const uint32_t*>(p + 1024)[w8 + 8];
        };
        float acc[P][4];
#pragma unroll
        for (int p = 0; p < P; ++p) acc[p][0] = acc[p][1] = acc[p][2] = acc[p][3] = 0.f;
        uint4 na[AHEAD], nb[AHEAD];
        uint32_t ta[AHEAD], tb[AHEAD];
#pragma unroll
        for (int i = 0; i < AHEAD; ++i) part(i, na[i], nb[i], ta[i], tb[i]);
#pragma unroll 1
        for (int k = 0; k < K / 256; ++k) {
            const uint4 wa = na[0], wb = nb[0];
            const uint32_t ga = ta[0], gb = tb[0];
#pragma unroll
            for (int i = 0; i + 1 < AHEAD; ++i) { na[i] = na[i + 1]; nb[i] = nb[i + 1]; ta[i] = ta[i + 1]; tb[i] = tb[i + 1]; }
            if (k + AHEAD < K / 256) part(k + AHEAD, na[AHEAD - 1], nb[AHEAD - 1], ta[AHEAD - 1], tb[AHEAD - 1]);
            const uint32_t ua[4] = {wa.x, wa.y, wa.z, wa.w}, ub[4] = {wb.x, wb.y, wb.z, wb.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int g = 4 * k + j;
                const uint32_t x = ua[j], y = ub[j], m = 0x03030303u;
                const float fa = step_of((ga >> (8 * j)) & 255u), fb = step_of((gb >> (8 * j)) & 255u);
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    const uint4 z = *reinterpret_cast<const uint4*>(q[8 * p + w8][g][l4]);
                    int c[4] = {0, 0, 0, 0};
                    mma_u8s8(c, x & m, y & m, (x >> 2) & m, (y >> 2) & m, z.x, z.y);
                    mma_u8s8(c, (x >> 4) & m, (y >> 4) & m, (x >> 6) & m, (y >> 6) & m, z.z, z.w);
                    const float4 s = *reinterpret_cast<const float4*>(&xs[g][8 * p + 2 * l4]);
                    acc[p][0] += fa * ((float)c[0] * s.x + s.y);
                    acc[p][1] += fa * ((float)c[1] * s.z + s.w);
                    acc[p][2] += fb * ((float)c[2] * s.x + s.y);
                    acc[p][3] += fb * ((float)c[3] * s.z + s.w);
                }
            }
        }
#pragma unroll
        for (int p = 0; p < P; ++p)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = 8 * p + 2 * l4 + (i & 1), v = tile * 16 + w8 + (i & 2) * 4;
                if (r < M && v < V) out[(size_t)r * ld + v] = acc[p][i];
            }
    }
}

extern "C" __global__ void __launch_bounds__(256) dsv41_ds_head2_scan8(const half* __restrict__ xh, const uint8_t* __restrict__ code, float* __restrict__ out, long long ld, int M, int V) {
    scan_body<1>(xh, code, out, ld, M, V);
}
extern "C" __global__ void __launch_bounds__(256) dsv41_ds_head2_scan16(const half* __restrict__ xh, const uint8_t* __restrict__ code, float* __restrict__ out, long long ld, int M, int V) {
    scan_body<2>(xh, code, out, ld, M, V);
}

// scores [S, V] after the Markov sum: in every stretch of 2,048 words the best four get their head score from all six bits instead of two, on the unrounded inputs.
// Grid (ceil(V / 2048), S), 256 threads: two warps a word. base [rows, ld] is scan's out; row of slot s is s * per + at.
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_head2_again(float* __restrict__ scores, const float* __restrict__ base, long long ld, const half* __restrict__ xh,
                     const uint8_t* __restrict__ code, const unsigned long long* __restrict__ rest, const uint8_t* __restrict__ fine,
                     int V, int per, int at, float alpha) {
    constexpr int K = 5120, C = 2048, TOP = 4;
    __shared__ float tv[8];
    __shared__ int ti[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, c0 = blockIdx.x * C, s = blockIdx.y;
    float* sc = scores + (size_t)s * V;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { const int w = c0 + i * 256 + tid; v[i] = w < V ? sc[w] : -INFINITY; }
    int word = -1;
#pragma unroll 1
    for (int k = 0; k < TOP; ++k) {
        float bv = -INFINITY;
        int bi = 1 << 30;
#pragma unroll
        for (int i = 0; i < 8; ++i) if (v[i] > bv) { bv = v[i]; bi = i * 256 + tid; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        __syncthreads();
        if (lane == 0) { tv[warp] = bv; ti[warp] = bi; }
        __syncthreads();
        bv = tv[0]; bi = ti[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) if (tv[w] > bv || (tv[w] == bv && ti[w] < bi)) { bv = tv[w]; bi = ti[w]; }
        if ((bi & 255) == tid && bi < C) v[bi >> 8] = -INFINITY;
        if (k == warp >> 1) word = bi < C ? c0 + bi : -1;
    }
    if (word < 0) return;
    const half* x = xh + (size_t)(s * per + at) * K;
    // five code words of sixteen weights a lane, all asked for before the first is used
    uint32_t t[5];
    unsigned long long n[5];
    uint8_t fs[5], es[5];
    uint2 u[5][4];
#pragma unroll
    for (int q = 0; q < 5; ++q) {
        const int i = q * 64 + (warp & 1) * 32 + lane, k = i >> 4, l = (i >> 2) & 3, j = i & 3, g = 4 * k + j;
        const uint8_t* p = piece(code, word, k);
        t[q] = reinterpret_cast<const uint32_t*>(p)[(word & 15) * 16 + 4 * l + j];
        fs[q] = p[1024 + (word & 15) * 4 + j];
        n[q] = rest[(size_t)word * (K / 16) + i];
        es[q] = fine[(size_t)word * (K / 64) + g];
#pragma unroll
        for (int h = 0; h < 4; ++h) u[q][h] = *reinterpret_cast<const uint2*>(x + g * 64 + 16 * h + 4 * l);
    }
    float sum = 0.f;
#pragma unroll
    for (int q = 0; q < 5; ++q) {
        float a = 0.f, b = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h)
#pragma unroll
            for (int y = 0; y < 4; ++y) {
                const float z = f16_at(y < 2 ? u[q][h].x : u[q][h].y, y & 1);
                a += z * ((float)((t[q] >> (8 * y + 2 * h)) & 3u) - 1.5f);
                b += z * ((float)((uint32_t)(n[q] >> (16 * h + 4 * y)) & 15u) - 7.5f);
            }
        sum += step_of(fs[q]) * a + step_of(es[q]) * b;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) tv[warp] = sum;
    __syncthreads();
    if (lane == 0 && !(warp & 1)) sc[word] += alpha * (tv[warp] + tv[warp + 1] - base[(size_t)(s * per + at) * ld + word]);
}

// At start, a slice of N words (whole blocks of 128): w [N, K] f32 = the EXL3 head's output turn (Hadamard over 128 words, svh) of its unpacked weights q [K, N] f16.
extern "C" __global__ void __launch_bounds__(128)
dsv41_ds_head2_turn(const half* __restrict__ q, const half* __restrict__ svh, float* __restrict__ w, int N) {
    const int lane = threadIdx.x & 31, nb = blockIdx.x, k = blockIdx.y * 4 + (threadIdx.x >> 5), c = nb * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __half2float(q[(size_t)k * N + c + j]);
    tf_exl3::fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) w[(size_t)(c + j) * 5120 + k] = v[j] * tf_exl3::HAD_SCALE * __half2float(svh[c + j]);
}

// ... and its two copies (word 0 of the slice starts a tile). One warp a word and group of 64; the coarse step is the best of six, the fine one just covers what is left. bad counts weights the fine step cannot cover.
extern "C" __global__ void __launch_bounds__(256)
dsv41_ds_head2_pack(const float* __restrict__ w, uint8_t* __restrict__ code, unsigned long long* __restrict__ rest, uint8_t* __restrict__ fine, int N, int* __restrict__ bad) {
    constexpr int G = 80;
    const int lane = threadIdx.x & 31, i = blockIdx.x * 8 + (threadIdx.x >> 5), word = i / G, g = i % G;
    if (word >= N) return;
    float v[2] = {w[(size_t)word * 5120 + g * 64 + 2 * lane], w[(size_t)word * 5120 + g * 64 + 2 * lane + 1]};
    auto most = [&](float x) { for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o)); return x; };
    auto total = [&](float x) { for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o); return x; };
    auto byte_of = [&](float x, bool up) { const int z = (int)(__float_as_uint(x) - (111u << 23)); return (uint32_t)max(0, min(255, (z + (up ? (1 << 19) - 1 : 1 << 18)) >> 19)); };
    auto code_of = [&](float x, float st, float mid, float hi) { return fminf(fmaxf(rintf(x / st + mid), 0.f), hi); };
    const float top = most(fmaxf(fabsf(v[0]), fabsf(v[1])));
    const float cut[6] = {.8f, .65f, .55f, .45f, .38f, .33f};
    uint32_t bs = 0;
    float be = INFINITY;
    for (int c = 0; c < 6; ++c) {
        const uint32_t s = byte_of(top * cut[c] / 1.5f, false);
        const float st = step_of(s);
        float e = 0.f;
        for (int j = 0; j < 2; ++j) { const float d = v[j] - (code_of(v[j], st, 1.5f, 3.f) - 1.5f) * st; e += d * d; }
        e = total(e);
        if (e < be) { be = e; bs = s; }
    }
    const float st = step_of(bs);
    float d[2];
    uint32_t t[2];
    for (int j = 0; j < 2; ++j) { const float z = code_of(v[j], st, 1.5f, 3.f); t[j] = (uint32_t)z; d[j] = v[j] - (z - 1.5f) * st; }
    const uint32_t fs = byte_of(most(fmaxf(fabsf(d[0]), fabsf(d[1]))) / 7.5f, true);
    const float ft = step_of(fs);
    int miss = 0;
    uint32_t cw[4] = {0, 0, 0, 0};
    unsigned long long rw[4] = {0, 0, 0, 0};
    for (int j = 0; j < 2; ++j) {
        const float n = code_of(d[j], ft, 7.5f, 15.f);
        miss += fabsf(d[j] - (n - 7.5f) * ft) > .5001f * ft;
        const int c = 2 * lane + j, l = (c >> 2) & 3;
        cw[l] |= t[j] << (8 * (c & 3) + 2 * (c >> 4));
        rw[l] |= (unsigned long long)(uint32_t)n << (4 * (4 * (c >> 4) + (c & 3)));
    }
    const size_t at = (size_t)word * 320 + (g >> 2) * 16 + (g & 3);
    uint8_t* p = code + (piece(code, word, g >> 2) - code);
    for (int l = 0; l < 4; ++l) {
        uint32_t lo = (uint32_t)rw[l], hi = (uint32_t)(rw[l] >> 32);
        for (int o = 16; o > 0; o >>= 1) { cw[l] |= __shfl_xor_sync(0xffffffffu, cw[l], o); lo |= __shfl_xor_sync(0xffffffffu, lo, o); hi |= __shfl_xor_sync(0xffffffffu, hi, o); }
        if (lane == 0) { reinterpret_cast<uint32_t*>(p)[(word & 15) * 16 + 4 * l + (g & 3)] = cw[l]; rest[at + 4 * l] = (unsigned long long)hi << 32 | lo; }
    }
    if (lane == 0) { p[1024 + (word & 15) * 4 + (g & 3)] = (uint8_t)bs; fine[(size_t)word * G + g] = (uint8_t)fs; }
    if (miss) atomicAdd(bad, miss);
}
