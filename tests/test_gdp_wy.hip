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

int main() {
    const int T = 2048, H = 24;
    const size_t fused_n = (size_t)T * ncx::gdppp::FUSED_STRIDE;
    const size_t ssm_n = (size_t)H * 64 * 128;
    const size_t out_n = (size_t)T * H * 64;
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);
    std::vector<__nv_bfloat16> h_fused(fused_n);
    for (auto& x : h_fused) x = __float2bfloat16(ud(rng));
    std::vector<float> h_A(H), h_dt(H), h_ssm0(ssm_n);
    for (int i = 0; i < H; ++i) { h_A[i] = -1.0f + 0.1f * i; h_dt[i] = -0.5f; }
    for (auto& x : h_ssm0) x = ud(rng) * 0.2f;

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
    printf("launch_gdp_wy_gfx12 ok=%d err=%s\n", (int)ok, cudaGetErrorString(cudaGetLastError()));

    std::vector<__nv_bfloat16> o1(out_n), o2(out_n);
    std::vector<float> s1(ssm_n), s2(ssm_n);
    cudaMemcpy(o1.data(), d_o1, out_n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(o2.data(), d_o2, out_n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(s1.data(), d_s1, ssm_n * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(s2.data(), d_s2, ssm_n * 4, cudaMemcpyDeviceToHost);

    float max_o = 0, max_s = 0; int bad_o = 0, bad_s = 0;
    for (size_t i = 0; i < out_n; ++i) {
        float a = __bfloat162float(o1[i]), b = __bfloat162float(o2[i]);
        float e = fabsf(a - b);
        if (e > max_o) max_o = e;
        if (e > 0.05f && bad_o < 5) { printf("  out mismatch idx=%zu (t=%zu h=%zu dv=%zu): ref=%.5f new=%.5f\n", i, i/(H*64), (i/64)%H, i%64, a, b); bad_o++; }
    }
    for (size_t i = 0; i < ssm_n; ++i) {
        float e = fabsf(s1[i] - s2[i]);
        if (e > max_s) max_s = e;
        if (e > 0.05f && bad_s < 5) { printf("  ssm mismatch idx=%zu (h=%zu dv=%zu dk=%zu): ref=%.5f new=%.5f\n", i, i/(64*128), (i/128)%64, i%128, s1[i], s2[i]); bad_s++; }
    }
    printf("MAX_ABS_ERR: out=%.6f  ssm=%.6f\n", max_o, max_s);
    return 0;
}
