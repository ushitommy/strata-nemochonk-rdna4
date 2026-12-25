#include <cstdio>
#include <cmath>
#include <vector>
#include <random>
#include "cuda_runtime.h"
#include "cuda_bf16.h"
static inline int hip_grouped_arch_gen() { return 12; }
#include "ncx_dsa_prefill.cuh"


int main() {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> ud(-0.5f, 0.5f);

    // 1. Test DSA Indexer scores (T=128, pos_start=64, idx_heads=4, idx_dim=128)
    {
        const int T = 128, pos_start = 64, max_kv = pos_start + T, H = 4, D = 128;
        const float w_scale = 1.0f / sqrtf((float)(D * H));
        std::vector<__nv_bfloat16> hQ(T * H * D), hW(T * H), hK(max_kv * D);
        for (auto& x : hQ) x = __float2bfloat16(ud(rng));
        for (auto& x : hW) x = __float2bfloat16(ud(rng));
        for (auto& x : hK) x = __float2bfloat16(ud(rng));

        __nv_bfloat16 *dQ, *dW, *dK; float *dS;
        cudaMalloc(&dQ, hQ.size() * 2); cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dW, hW.size() * 2); cudaMemcpy(dW, hW.data(), hW.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dK, hK.size() * 2); cudaMemcpy(dK, hK.data(), hK.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dS, (size_t)T * max_kv * 4); cudaMemset(dS, 0, (size_t)T * max_kv * 4);

        dim3 grid((max_kv + 63) / 64, (T + 63) / 64);
        ncx::dsapp::k_dsa_indexer_scores_gfx12<<<grid, 128>>>(dQ, dW, dK, dS, pos_start, T, max_kv, H, w_scale);
        cudaDeviceSynchronize();
        std::vector<float> hS(T * max_kv);
        cudaMemcpy(hS.data(), dS, hS.size() * 4, cudaMemcpyDeviceToHost);

        float max_e = 0.0f;
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j <= pos_start + t; ++j) {
                float ref = 0.0f;
                for (int h = 0; h < H; ++h) {
                    float dot = 0.0f;
                    for (int k = 0; k < D; ++k) dot += __bfloat162float(hQ[(t * H + h) * D + k]) * __bfloat162float(hK[j * D + k]);
                    ref += (__bfloat162float(hW[t * H + h]) * w_scale) * fmaxf(0.0f, dot);
                }
                max_e = fmaxf(max_e, fabsf(ref - hS[t * max_kv + j]));
            }
        }
        printf("DSA Indexer MAX_ABS_ERR = %.6f (err=%s)\n", max_e, cudaGetErrorString(cudaGetLastError()));
        cudaFree(dQ); cudaFree(dW); cudaFree(dK); cudaFree(dS);
    }

    // 2. Test DSA MQA Dense & Sparse vs k_mqa_prefill_whole_row_portable
    for (int sparse : {0, 1}) {
        const int T = 64, pos = 128, kv_tot = pos + T, H = 16, D = 256, top = 64;
        std::vector<__nv_bfloat16> hQ(T * H * D), hK(kv_tot * D), hV(kv_tot * D);
        for (auto& x : hQ) x = __float2bfloat16(ud(rng));
        for (auto& x : hK) x = __float2bfloat16(ud(rng));
        for (auto& x : hV) x = __float2bfloat16(ud(rng));
        std::vector<int32_t> hIdx(T * top);
        for (int t = 0; t < T; ++t) for (int i = 0; i < top; ++i) hIdx[t * top + i] = (i * 2) % (pos + t + 1);

        __nv_bfloat16 *dQ, *dK, *dV, *dO1, *dO2; int32_t* dIdx = nullptr;
        cudaMalloc(&dQ, hQ.size() * 2); cudaMemcpy(dQ, hQ.data(), hQ.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dK, hK.size() * 2); cudaMemcpy(dK, hK.data(), hK.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dV, hV.size() * 2); cudaMemcpy(dV, hV.data(), hV.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dO1, hQ.size() * 2); cudaMalloc(&dO2, hQ.size() * 2);
        if (sparse) { cudaMalloc(&dIdx, hIdx.size() * 4); cudaMemcpy(dIdx, hIdx.data(), hIdx.size() * 4, cudaMemcpyHostToDevice); }

        ncx::dsapp::k_mqa_prefill_whole_row_portable<<<T, 512>>>(dQ, dK, dV, dIdx, top, dO1, pos, H);
        if (sparse) ncx::dsapp::k_mqa_prefill_tc_w4_gfx12<true><<<T, 128>>>(dQ, dK, dV, dIdx, top, dO2, pos, H, T);
        else        ncx::dsapp::k_mqa_prefill_tc_w4_gfx12<false><<<T, 128>>>(dQ, dK, dV, nullptr, 0, dO2, pos, H, T);
        cudaDeviceSynchronize();
        std::vector<__nv_bfloat16> o1(hQ.size()), o2(hQ.size());
        cudaMemcpy(o1.data(), dO1, o1.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o2.data(), dO2, o2.size() * 2, cudaMemcpyDeviceToHost);
        float max_e = 0.0f;
        for (size_t i = 0; i < o1.size(); ++i) max_e = fmaxf(max_e, fabsf(__bfloat162float(o1[i]) - __bfloat162float(o2[i])));
        printf("DSA MQA (sparse=%d) MAX_ABS_ERR = %.6f (err=%s)\n", sparse, max_e, cudaGetErrorString(cudaGetLastError()));
        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO1); cudaFree(dO2); if (dIdx) cudaFree(dIdx);
    }
    return 0;
}
