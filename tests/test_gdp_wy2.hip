#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include "cuda_runtime.h"
#include "cuda_bf16.h"
static void (*g_probe)(const char*) = nullptr;
static inline int hip_grouped_arch_gen() { return 12; }
#include "ncx_kernels.hpp"
#include "ncx_gdp_prefill.cuh"

void run_case(int T, int H, float scale, float A_val, float dt_val) {
    const size_t fused_n = (size_t)T * ncx::gdppp::FUSED_STRIDE;
    const size_t ssm_n = (size_t)H * 64 * 128;
    const size_t out_n = (size_t)T * H * 64;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> ud(-scale, scale);
    std::vector<__nv_bfloat16> h_fused(fused_n);
    for (auto& x : h_fused) x = __float2bfloat16(ud(rng));
    std::vector<float> h_A(H, A_val), h_dt(H, dt_val), h_ssm0(ssm_n);
    for (auto& x : h_ssm0) x = ud(rng) * 0.5f;

    __nv_bfloat16 *d_fused, *d_o1, *d_o2;
    float *d_A, *d_dt, *d_s1, *d_s2;
    cudaMalloc(&d_fused, fused_n * 2); cudaMemcpy(d_fused, h_fused.data(), fused_n * 2, cudaMemcpyHostToDevice);
    cudaMalloc(&d_A, H * 4); cudaMemcpy(d_A, h_A.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_dt, H * 4); cudaMemcpy(d_dt, h_dt.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_s1, ssm_n * 4); cudaMemcpy(d_s1, h_ssm0.data(), ssm_n * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_s2, ssm_n * 4); cudaMemcpy(d_s2, h_ssm0.data(), ssm_n * 4, cudaMemcpyHostToDevice);
    cudaMalloc(&d_o1, out_n * 2); cudaMalloc(&d_o2, out_n * 2);

    ncx::gdppp::k_gdp_scan_prompt<<<dim3(H, 8), 128>>>(d_fused, d_A, d_dt, d_s1, d_o1, T, H, -1e30f);
    bool ok = ncx::gdppp::launch_gdp_wy_gfx12(d_fused, d_A, d_dt, d_s2, d_o2, T, H, -1e30f, 0);
    cudaDeviceSynchronize();
    std::vector<__nv_bfloat16> o1(out_n), o2(out_n);
    std::vector<float> s1(ssm_n), s2(ssm_n);
    cudaMemcpy(o1.data(), d_o1, out_n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(o2.data(), d_o2, out_n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(s1.data(), d_s1, ssm_n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(s2.data(), d_s2, ssm_n * 4, cudaMemcpyDeviceToHost);

    float max_o = 0, max_s = 0; int nan_o = 0, nan_s = 0;
    for (size_t i = 0; i < out_n; ++i) {
        float a = __bfloat162float(o1[i]), b = __bfloat162float(o2[i]);
        if (std::isnan(b) || std::isinf(b)) nan_o++;
        else max_o = fmaxf(max_o, fabsf(a - b));
    }
    for (size_t i = 0; i < ssm_n; ++i) {
        if (std::isnan(s2[i]) || std::isinf(s2[i])) nan_s++;
        else max_s = fmaxf(max_s, fabsf(s1[i] - s2[i]));
    }
    printf("T=%4d H=%2d scale=%.1f A=%.1f dt=%.1f | ok=%d max_o=%.5f max_s=%.5f nan=(%d,%d)\n", T, H, scale, A_val, dt_val, (int)ok, max_o, max_s, nan_o, nan_s);
    cudaFree(d_fused); cudaFree(d_A); cudaFree(d_dt); cudaFree(d_s1); cudaFree(d_s2); cudaFree(d_o1); cudaFree(d_o2);
}

int main() {
    run_case(64, 24, 2.0f, -1.0f, 0.0f);
    run_case(137, 24, 2.0f, -1.0f, 0.0f);
    run_case(1024, 24, 4.0f, 0.5f, 2.0f);
    run_case(1024, 24, 4.0f, -3.0f, -3.0f);
    run_case(1024, 24, 1.0f, 2.0f, 5.0f);
    return 0;
}
