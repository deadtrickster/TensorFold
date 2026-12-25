// rg_test: router picks and weights from the reference kernel (gemv 16x8x2, select) against cuBLAS bf16 logits +
// tf_dsv41_router_wnorm + tf_dsv41_router_exact_select. Bitwise compare; timing of both.
// usage: rg_test W.bin BIAS.bin X.bin R [K slots scale]
#include "deepseek_v41/router_gemv.cu"
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cstring>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("cuda %s at %d\n", cudaGetErrorString(e_), __LINE__); exit(2); } } while (0)
static std::vector<char> rd(const char* p) {
    FILE* f = fopen(p, "rb"); if (!f) { printf("open %s\n", p); exit(2); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<char> b(n); if (fread(b.data(), 1, n, f) != (size_t)n) exit(2); fclose(f); return b;
}
int main(int argc, char** argv) {
    const int E = 384, D = dsv41_rg::D, R = atoi(argv[4]), K = 6, slots = 7;
    auto w = rd(argv[1]), bias = rd(argv[2]), x = rd(argv[3]);
    if ((int)w.size() != E * D * 2 || (int)x.size() < R * D * 2) { printf("sizes\n"); return 2; }
    uint16_t *dw, *dx; float *db, *dlg, *dlg2, *dwts, *dwts2, *dwn; int *dpick, *dpick2, *dcnt, *drec;
    CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&dx, (size_t)R * D * 2)); CK(cudaMalloc(&db, E * 4));
    CK(cudaMalloc(&dlg, (size_t)R * E * 4)); CK(cudaMalloc(&dlg2, (size_t)R * E * 4)); CK(cudaMalloc(&dwn, E * 4));
    CK(cudaMalloc(&dwts, (size_t)R * slots * 4)); CK(cudaMalloc(&dwts2, (size_t)R * slots * 4));
    CK(cudaMalloc(&dpick, (size_t)R * slots * 4)); CK(cudaMalloc(&dpick2, (size_t)R * slots * 4));
    CK(cudaMalloc(&dcnt, 4096 * 4)); CK(cudaMemset(dcnt, 0, 4096 * 4)); CK(cudaMalloc(&drec, 4)); CK(cudaMemset(drec, 0, 4));
    CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), (size_t)R * D * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, bias.data(), E * 4, cudaMemcpyHostToDevice));
    dsv41_rg::Args a{}; a.x = dx; a.xs = D; a.w = dw; a.bias = db; a.pick = dpick; a.wts = dwts; a.lg = dlg; a.cnt = dcnt;
    a.R = R; a.E = E; a.K = K; a.slots = slots; a.select = 1; a.scale = 1.5f; a.kit = 1; a.group = 0; a.eps = 0.0f;
    a.prune.on = 0;
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    CK(dsv41_rg::dispatch(a, 16, 8, 2, 0)); CK(cudaDeviceSynchronize());
    cudaEventRecord(e0); for (int i = 0; i < 20; ++i) dsv41_rg::dispatch(a, 16, 8, 2, 0); cudaEventRecord(e1); CK(cudaEventSynchronize(e1));
    float t_ref; cudaEventElapsedTime(&t_ref, e0, e1);
    cublasHandle_t h; cublasCreate(&h);
    dsv41_rg::Args b = a; b.pick = dpick2; b.wts = dwts2; b.lg = dlg2;
    const float one = 1.0f, zero = 0.0f;
    auto fast = [&]() {
        // lg2[R, E] = x[R, D] w[E, D]^T: column-major C[E, R] = W^T(E x D) X(D x R)
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, E, R, D, &one, dw, CUDA_R_16BF, D, dx, CUDA_R_16BF, D, &zero, dlg2, CUDA_R_32F, E,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        tf_dsv41_router_wnorm<<<(E + 7) / 8, 256>>>(dw, dwn, E);
        tf_dsv41_router_exact_select<<<(R + 7) / 8, 256>>>(b, dwn, drec);
    };
    fast(); CK(cudaDeviceSynchronize());
    int rec = 0; CK(cudaMemcpy(&rec, drec, 4, cudaMemcpyDeviceToHost));
    cudaEventRecord(e0); for (int i = 0; i < 20; ++i) fast(); cudaEventRecord(e1); CK(cudaEventSynchronize(e1));
    float t_fast; cudaEventElapsedTime(&t_fast, e0, e1);
    std::vector<int> p1(R * slots), p2(R * slots); std::vector<float> w1(R * slots), w2(R * slots);
    CK(cudaMemcpy(p1.data(), dpick, p1.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(p2.data(), dpick2, p2.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(w1.data(), dwts, w1.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(w2.data(), dwts2, w2.size() * 4, cudaMemcpyDeviceToHost));
    int bad_p = 0, bad_w = 0;
    for (size_t i = 0; i < p1.size(); ++i) { bad_p += p1[i] != p2[i]; bad_w += memcmp(&w1[i], &w2[i], 4) != 0; }
    // the plain tensor-core picks (no exact pass), to show the filter is needed
    std::vector<float> lgf(R * E); CK(cudaMemcpy(lgf.data(), dlg2, lgf.size() * 4, cudaMemcpyDeviceToHost));
    printf("R=%d picks differ %d, weights differ %d (of %d); exact recomputes %.1f a row; ref %.1f us, fast %.1f us\n",
           R, bad_p, bad_w, R * slots, rec / 1.0 / R, t_ref * 1000 / 20, t_fast * 1000 / 20);
    return bad_p || bad_w ? 1 : 0;
}
