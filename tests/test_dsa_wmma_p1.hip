#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include "cuda_runtime.h"
#include "cuda_bf16.h"

namespace ncx { namespace dsapp {
#include "ncx_hip_dsa_wmma.cuh"
}}

static inline __nv_bfloat16 h_f2bf(float f) { return __float2bfloat16_rn(f); }
static inline float h_bf2f(__nv_bfloat16 b) { return __bfloat162float(b); }

int main() {
    using namespace ncx::dsapp;
    auto randf = [](int seed) -> float {
        unsigned x = (unsigned)seed * 2654435761u + 12345u;
        x ^= x >> 13; x *= 1274126177u; x ^= x >> 16;
        return ((float)(x & 0xFFFF) / 32768.0f - 1.0f) * 0.5f;
    };

    // 1. Test k_dsa_indexer_scores_gfx12 (flipped grid) + k_dsa_indexer_scores_smallt_gfx12 (T=1, 2, 3, 5, 8)
    for (int T : {1, 2, 3, 5, 8, 73}) {
        const int pos_start = 259;
        const int max_kv = pos_start + T;
        const int H = 8, D = 128;
        const float w_scale = 1.0f / sqrtf((float)(H * D));
        std::vector<__nv_bfloat16> hQ(T * H * D), hW(T * H), hK(max_kv * D);
        for (size_t i = 0; i < hQ.size(); ++i) hQ[i] = h_f2bf(randf((int)i + T * 17));
        for (size_t i = 0; i < hW.size(); ++i) hW[i] = h_f2bf(randf((int)i + 999) * 2.0f);
        for (size_t i = 0; i < hK.size(); ++i) hK[i] = h_f2bf(randf((int)i + 7777));

        std::vector<float> ref(T * max_kv, -999.0f);
        for (int t = 0; t < T; ++t) {
            int lim = pos_start + t;
            for (int j = 0; j <= lim; ++j) {
                float tot = 0.0f;
                for (int h = 0; h < H; ++h) {
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d)
                        dot += h_bf2f(hQ[(t * H + h) * D + d]) * h_bf2f(hK[j * D + d]);
                    float w = h_bf2f(hW[t * H + h]) * w_scale;
                    tot += w * (dot > 0.0f ? dot : 0.0f);
                }
                ref[t * max_kv + j] = tot;
            }
        }

        __nv_bfloat16 *dQ, *dW, *dK;
        float *dS;
        hipMalloc(&dQ, hQ.size() * 2); hipMemcpy(dQ, hQ.data(), hQ.size() * 2, hipMemcpyHostToDevice);
        hipMalloc(&dW, hW.size() * 2); hipMemcpy(dW, hW.data(), hW.size() * 2, hipMemcpyHostToDevice);
        hipMalloc(&dK, hK.size() * 2); hipMemcpy(dK, hK.data(), hK.size() * 2, hipMemcpyHostToDevice);
        hipMalloc(&dS, ref.size() * 4); hipMemset(dS, 0, ref.size() * 4);

        if (T >= 32) {
            dim3 grid((T + 63) / 64, (max_kv + 63) / 64);
            k_dsa_indexer_scores_gfx12<<<grid, 128>>>(dQ, dW, dK, dS, pos_start, T, max_kv, H, w_scale);
        } else {
            dim3 grid((max_kv + 127) / 128, (T + 1) / 2);
            k_dsa_indexer_scores_smallt_gfx12<<<grid, 128>>>(dQ, dW, dK, dS, pos_start, T, max_kv, w_scale);
        }
        hipDeviceSynchronize();
        std::vector<float> got(ref.size());
        hipMemcpy(got.data(), dS, ref.size() * 4, hipMemcpyDeviceToHost);

        float max_err = 0.0f;
        for (int t = 0; t < T; ++t) {
            for (int j = 0; j <= pos_start + t; ++j) {
                float e = fabsf(got[t * max_kv + j] - ref[t * max_kv + j]);
                if (e > max_err) max_err = e;
            }
        }
        printf("Indexer T=%2d (%s) MAX_ABS_ERR=%.6f\n", T, T >= 32 ? "64x64" : "smallt", max_err);
        if (max_err > 1e-4f) return 1;
        hipFree(dQ); hipFree(dW); hipFree(dK); hipFree(dS);
    }

    // 2. Test k_mqa_prefill_tc_w4_gfx12: dense, sparse (causal > top), sparse (causal <= top with -1 padding!)
    for (int mode = 0; mode < 3; ++mode) {
        const int T = 19, H = 16, D = 256;
        const int pos = (mode == 2) ? 10 : 75;
        const int top = (mode == 2) ? 64 : 48; // mode 2 has causal_len <= top!
        const int max_kv = pos + T;
        std::vector<__nv_bfloat16> hQ(T * H * D), hK(max_kv * D), hV(max_kv * D);
        for (size_t i = 0; i < hQ.size(); ++i) hQ[i] = h_f2bf(randf((int)i + 11));
        for (size_t i = 0; i < hK.size(); ++i) hK[i] = h_f2bf(randf((int)i + 22));
        for (size_t i = 0; i < hV.size(); ++i) hV[i] = h_f2bf(randf((int)i + 33));
        std::vector<int32_t> hIdx(T * top, -1);
        for (int t = 0; t < T; ++t) {
            int cl = pos + t + 1;
            if (cl <= top) {
                for (int i = 0; i < cl; ++i) hIdx[t * top + i] = i;
            } else {
                for (int i = 0; i < top; ++i) hIdx[t * top + i] = (i * 3 + t) % cl;
            }
        }

        // Reference FP32 MQA
        std::vector<float> ref(T * H * D, 0.0f);
        for (int t = 0; t < T; ++t) {
            int cl = pos + t + 1;
            int nkv = (mode == 0) ? cl : top;
            for (int h = 0; h < H; ++h) {
                float mx = -1e30f;
                std::vector<float> sc(nkv, -1e30f);
                for (int i = 0; i < nkv; ++i) {
                    int p = (mode == 0) ? i : hIdx[t * top + i];
                    if (p < 0) continue;
                    float dot = 0.0f;
                    for (int d = 0; d < D; ++d) dot += h_bf2f(hQ[(t * H + h) * D + d]) * h_bf2f(hK[p * D + d]);
                    sc[i] = dot * 0.0625f;
                    if (sc[i] > mx) mx = sc[i];
                }
                float den = 0.0f;
                for (int i = 0; i < nkv; ++i) {
                    int p = (mode == 0) ? i : hIdx[t * top + i];
                    if (p < 0) continue;
                    float ev = expf(sc[i] - mx);
                    den += ev;
                    for (int d = 0; d < D; ++d) ref[(t * H + h) * D + d] += ev * h_bf2f(hV[p * D + d]);
                }
                for (int d = 0; d < D; ++d) ref[(t * H + h) * D + d] /= den;
            }
        }

        __nv_bfloat16 *dQ, *dK, *dV, *dO;
        int32_t *dIdx = nullptr;
        hipMalloc(&dQ, hQ.size() * 2); hipMemcpy(dQ, hQ.data(), hQ.size() * 2, hipMemcpyHostToDevice);
        hipMalloc(&dK, hK.size() * 2); hipMemcpy(dK, hK.data(), hK.size() * 2, hipMemcpyHostToDevice);
        hipMalloc(&dV, hV.size() * 2); hipMemcpy(dV, hV.data(), hV.size() * 2, hipMemcpyHostToDevice);
        hipMalloc(&dO, hQ.size() * 2); hipMemset(dO, 0, hQ.size() * 2);
        if (mode > 0) { hipMalloc(&dIdx, hIdx.size() * 4); hipMemcpy(dIdx, hIdx.data(), hIdx.size() * 4, hipMemcpyHostToDevice); }

        if (mode == 0) k_mqa_prefill_tc_w4_gfx12<false><<<T, 128>>>(dQ, dK, dV, nullptr, 0, dO, pos, H, T);
        else k_mqa_prefill_tc_w4_gfx12<true><<<T, 128>>>(dQ, dK, dV, dIdx, top, dO, pos, H, T);
        hipDeviceSynchronize();
        std::vector<__nv_bfloat16> got(hQ.size());
        hipMemcpy(got.data(), dO, hQ.size() * 2, hipMemcpyDeviceToHost);

        float max_err = 0.0f;
        for (size_t i = 0; i < got.size(); ++i) {
            float e = fabsf(h_bf2f(got[i]) - ref[i]);
            if (e > max_err) max_err = e;
        }
        printf("MQA mode=%d MAX_ABS_ERR=%.6f\n", mode, max_err);
        if (max_err > 5e-3f) return 1;
        hipFree(dQ); hipFree(dK); hipFree(dV); hipFree(dO); if (dIdx) hipFree(dIdx);
    }
    printf("ALL DSA PHASE1 UNIT TESTS PASSED!\n");
    return 0;
}
