// Copy of src/tensorfold/families/deepseek_v41/cuda/pfdense_k8.cu (blob f99f10d92688): sass_check.sh



// pfdense (TF_DSV41_PF_DENSE=fused) at K2 = 8 (4 bits): strips and lanes, every config of pfdense_args.h
#include "pfdense.cuh"

#define DSV41_PFD_K2 8
#define DSV41_PFD_LN false
DSV41_PFD_CFGS(DSV41_PFD_INST)
template __global__ void dsv41_pfd::pfd_dequant_kernel<8, false>(const uint32_t* __restrict__, long long, long long,
    half* __restrict__, int);
#undef DSV41_PFD_LN
#define DSV41_PFD_LN true
DSV41_PFD_CFGS(DSV41_PFD_INST)
template __global__ void dsv41_pfd::pfd_dequant_kernel<8, true>(const uint32_t* __restrict__, long long, long long,
    half* __restrict__, int);

DSV41_PFD_WIDTH(8)

// The 8-bit GEMM at 4 bits. The rotations that feed it do not depend on the width: pfdense_k10.cu's.
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_pfd_fp8_k8(
    const dsv41_pfd::Args a, const float* __restrict__ xsc) {
    dsv41_pfd::pfd_fp8_body<8, false>(a, xsc);
}
extern "C" __global__ void __launch_bounds__(256, 2) tf_exl3_pfd_fp8_lanes_k8(
    const dsv41_pfd::Args a, const float* __restrict__ xsc) {
    dsv41_pfd::pfd_fp8_body<8, true>(a, xsc);
}

// TF_DSV41_PF_DENSE_JOIN (kernels_pfd_join.zig): the same bytes as tf_exl3_pfd_fp8_lanes_k8, jayleaton's kernels (pfdense_fp8.cuh)
#include "pfdense_fp8.cuh"
extern "C" __global__ void __launch_bounds__(256, 2) tf_dsv41_pfd_fp8_128_lanes_k8(
    const dsv41_pfd::Args a, const float* __restrict__ xsc, int cs_out) {
    dsv41_pfd::fp8_body<8, true>(a, xsc, cs_out);
}
extern "C" __global__ void __launch_bounds__(512, 1) tf_dsv41_pfd_fp8_256_lanes_k8(
    const dsv41_pfd::Args a, const float* __restrict__ xsc, int cs_out) {
    dsv41_pfd::fp8_body<8, true, dsv41_pfd::fp8::BM256, dsv41_pfd::fp8::WM256, dsv41_pfd::fp8::WN256, dsv41_pfd::fp8::NST256>(a, xsc, cs_out);
}
