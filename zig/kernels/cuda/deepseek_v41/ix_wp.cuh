// TF_DSV41_IX_WP_KERNEL: the search's head weights (attn.ix_wp, bf16 [32, 5120]) for small decode windows.
//
// At 2 to 12 rows cuBLASLt does not cut this product's K: one chain of m16n8k16 steps from k = 0 up, about 70 us on a DGX
// Spark (15 at one row, 19 at 16, where it cuts K), and the search behind it waits. This kernel walks the same chain and
// gives the same bytes (ix_wp.zig takes it only where the library's plan says one part, and compares them at every start).
// The chain itself is short (5 us on a 3090); what takes long is that each step waits for its loads. So every line of the
// matrix and of the rows is asked into the L2 first, all at once, and the CTA's two warps read 256 k of all of them
// together, in whole rows, into shared memory while they sum the 256 before: 16 steps last about as long as a trip to the L2.
#pragma once
#include "engram_x8.cuh"

namespace dsv41_ixw {

constexpr int WARPS = 2, NC = 8, KC = 256, STEPS = KC / 16;   // warps a CTA, outputs a warp; k a chunk, its steps
constexpr int COLS = WARPS * NC, ROWS = 16, LINES = COLS + ROWS;    // rows of the matrix and of the window in a chunk
constexpr int PITCH = KC / 2 + 4;    // u32s from row to row in shared memory: the 8 rows a warp reads at once lie in other banks
constexpr int READS = LINES * KC * 2 / (16 * 32 * WARPS);  // 16-byte reads a thread for a chunk

struct Args {
    const uint16_t* w;                 // bf16 [N, K]
    const uint16_t* x; long long xs;   // bf16 [M, K], row stride xs
    uint16_t* y; long long ys;         // bf16 [M, N], row stride ys
    int M, N, K;                       // M at most 16, N a multiple of COLS, K of KC
};

// `rows` rows of K values from `at` on: each 128-byte line read once by one of the CTA's threads, nobody waits for it
__device__ __forceinline__ void ask(const uint16_t* at, long long stride, int rows, int K, int t) {
    const int lines = K / 64;
    for (int i = t; i < rows * lines; i += 32 * WARPS) {
        const void* p = at + (i / lines) * stride + (i % lines) * 64;
        uint32_t gone;
        asm volatile("ld.global.u32 %0, [%1];" : "=r"(gone) : "l"(p));
    }
}

extern "C" __global__ void __launch_bounds__(32 * WARPS) tf_dsv41_ix_wp(const Args p) {
    __shared__ __align__(16) uint32_t buf[2][LINES][PITCH];            // the matrix's rows, then the window's
    const int t = threadIdx.x, lane = t & 31, g = lane >> 2, q = lane & 3, wc = (t >> 5) * NC;
    const int first = blockIdx.x * COLS;
    ask(p.w + static_cast<long long>(first) * p.K, p.K, COLS, p.K, t);
    ask(p.x, p.xs, p.M, p.K, t);
    // a row of a chunk is KC / 8 reads of 16 bytes, dealt to the threads in turn
    auto load = [&](uint4 (&in)[READS], int k) {
#pragma unroll
        for (int i = 0; i < READS; ++i) {
            const int n = i * 32 * WARPS + t, row = n / (KC / 8);
            // rows past the window repeat its last one; their sums are not stored
            const uint16_t* r = row < COLS ? p.w + static_cast<long long>(first + row) * p.K : p.x + static_cast<long long>(min(row - COLS, p.M - 1)) * p.xs;
            in[i] = *reinterpret_cast<const uint4*>(r + k + 8 * (n % (KC / 8)));
        }
    };
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint4 in[READS];
    load(in, 0);
#pragma unroll 1
    for (int k = 0, b = 0; k < p.K; k += KC, b ^= 1) {
#pragma unroll
        for (int i = 0; i < READS; ++i) {
            const int n = i * 32 * WARPS + t;
            *reinterpret_cast<uint4*>(&buf[b][n / (KC / 8)][4 * (n % (KC / 8))]) = in[i];
        }
        if (k + KC < p.K) load(in, k + KC);
        __syncthreads();
        const uint32_t (*w)[PITCH] = &buf[b][wc + g], (*x)[PITCH] = &buf[b][COLS + g];
#pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            const int o = 8 * s + q;
            const uint32_t a[4] = {x[0][o], x[8][o], x[0][o + 4], x[8][o + 4]};
            dsv41_x8::mma(acc, a, w[0][o], w[0][o + 4]);
        }
        __syncthreads();                                               // the other half is written next: nobody still reads it
    }
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int r = g + 8 * u;
        if (r < p.M) *reinterpret_cast<uint32_t*>(p.y + r * p.ys + first + wc + 2 * q) = dsv41_x8::rnd_bf16(acc[2 * u]) | (dsv41_x8::rnd_bf16(acc[2 * u + 1]) << 16);
    }
}

}  // namespace dsv41_ixw
