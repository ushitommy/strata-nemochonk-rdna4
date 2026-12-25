// ncx_hip_gdp_wmma.cuh - RDNA4 (gfx1200/gfx1201) ネイティブ Wave32 BF16 WMMA 版 Chunk-16 WY GDP プレフィルスキャン。
// ncx_gdp_prefill.cuh (namespace ncx::gdppp, STRATA_USE_HIP) からインクルードされる。
//
// Stage 1 (k_gdp_wy_prep_c16_gfx12): 全チャンク (C=16, M=48) を並列処理。
//   - 16x16x16 BF16 WMMA で Gram 行列 KQ[64,128] @ K^T[128,48] を 9 タイルのみで計算。
//   - FP32 並列前進代入で U0[48,64], O0[16,64], W[48,128], Qeff[16,128] を生成。
// Stage 2 (k_gdp_wy_scan_c16_gfx12): grid(H, 4), 128 スレッド (dv=16 行/ブロックで 16x16 WMMA を 100% 充填)。
//   - 状態 S^T[128,16] を FP32 レジスタに保持し、チャンクあたりわずか 14 WMMA/warp で更新。
#pragma once

#if defined(__GFX12__)
using gdp_bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
using gdp_f32x8_t  = float  __attribute__((ext_vector_type(8)));

__device__ __forceinline__ gdp_bf16x8_t gdp_ld_bf16x8(const __nv_bfloat16* p) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const uint32_t w[4] = {v.x, v.y, v.z, v.w};
    return __builtin_bit_cast(gdp_bf16x8_t, w);
}

__device__ __forceinline__ gdp_f32x8_t gdp_wmma_bf16(gdp_bf16x8_t a, gdp_bf16x8_t b, gdp_f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
#endif

constexpr size_t HIP_WY_W_OFF     = 0;                       // [48, 128] bf16 = 12288 B
constexpr size_t HIP_WY_KEND_OFF  = HIP_WY_W_OFF + 12288;    // [48, 128] bf16 = 12288 B
constexpr size_t HIP_WY_QEFF_OFF  = HIP_WY_KEND_OFF + 12288; // [16, 128] bf16 = 4096 B
constexpr size_t HIP_WY_U0_OFF    = HIP_WY_QEFF_OFF + 4096;  // [48,  64] bf16 = 6144 B
constexpr size_t HIP_WY_O0_OFF    = HIP_WY_U0_OFF + 6144;    // [16,  64] bf16 = 2048 B
constexpr size_t HIP_WY_GTOT_OFF  = HIP_WY_O0_OFF + 2048;    // [1] f32 (16 B padded)
constexpr size_t HIP_WY_CHUNK_BYTES = HIP_WY_GTOT_OFF + 16;  // 36880 B

// Stage 1: 全チャンク並列 WY 準備 (C=16, M=48), grid(sub_chunks, H), 128 threads
__global__ void __launch_bounds__(128, 2) k_gdp_wy_prep_c16_gfx12(
    const __nv_bfloat16* __restrict__ fused,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    uint8_t* __restrict__ ws_base,
    int t_base, int T, int H, float decay_lower_bound) {
#if defined(__GFX12__)
    const int ch = blockIdx.x;
    const int h = blockIdx.y;
    const int t0 = t_base + ch * 16;
    const int tc = min(16, T - t0);
    if (tc <= 0) return;
    const int mc = tc * 3;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int hi = lane >> 4;
    const int l_hk = hi * 8;

    uint8_t* cws = ws_base + ((size_t)ch * H + h) * HIP_WY_CHUNK_BYTES;
    __nv_bfloat16* ws_W    = reinterpret_cast<__nv_bfloat16*>(cws + HIP_WY_W_OFF);
    __nv_bfloat16* ws_Kend = reinterpret_cast<__nv_bfloat16*>(cws + HIP_WY_KEND_OFF);
    __nv_bfloat16* ws_Qeff = reinterpret_cast<__nv_bfloat16*>(cws + HIP_WY_QEFF_OFF);
    __nv_bfloat16* ws_U0   = reinterpret_cast<__nv_bfloat16*>(cws + HIP_WY_U0_OFF);
    __nv_bfloat16* ws_O0   = reinterpret_cast<__nv_bfloat16*>(cws + HIP_WY_O0_OFF);
    float* ws_gtot         = reinterpret_cast<float*>(cws + HIP_WY_GTOT_OFF);

    __shared__ float sG[64][49];
    __shared__ union {
        __align__(16) __nv_bfloat16 sKQ[64][136];
        float sW[48][129];
    } sh;
    __shared__ __align__(16) __nv_bfloat16 sQ_save[16][128];
    __shared__ float s_beta[48];
    __shared__ float s_kinv[48];
    __shared__ float s_gp[16];
    __shared__ float s_ge[16];
    __shared__ float s_gr[16][16];

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    // 1a. チャンク内累積減衰率
    if (tid < 16) {
        float g_val = 1.0f;
        if (tid < tc) {
            const float d_in = bf2f_u(fused[(size_t)(t0 + tid) * FUSED_STRIDE + D_OFF + h]) + bias_h;
            g_val = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
        }
        s_gp[tid] = g_val;
    }
    __syncthreads();
    if (tid < 16) {
        float f = 1.0f;
        for (int b = tid; b >= 0; --b) {
            s_gr[tid][b] = f;
            f *= s_gp[b];
        }
        s_ge[tid] = f;
    }
    __syncthreads();
    if (tid < 16) {
        const float gp_t = s_ge[tid];
        s_gp[tid] = gp_t;
        s_ge[tid] = (tid < tc) ? s_gr[tc - 1][tid] : 1.0f;
    }
    __syncthreads();

    // 1b. K[0..mc-1] と Q[0..tc-1] のロード・L2 正規化・K_end 書出し
    for (int idx = wid; idx < 64; idx += 4) {
        if (idx < 48) {
            if (idx < mc) {
                const int tl = idx / 3;
                const int u = idx - tl * 3;
                const __nv_bfloat16* row = fused + (size_t)(t0 + tl) * FUSED_STRIDE;
                const float4 kv = ld_bf16x4(row + K_OFF + (h * 3 + u) * 128 + lane * 4);
                const float kinv = rsqrtf(wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + 1e-6f);
                const float k0 = kv.x * kinv, k1 = kv.y * kinv, k2 = kv.z * kinv, k3 = kv.w * kinv;
                __nv_bfloat16 kb[4] = {f2bf_u(k0), f2bf_u(k1), f2bf_u(k2), f2bf_u(k3)};
                *reinterpret_cast<uint2*>(&sh.sKQ[idx][lane * 4]) = *reinterpret_cast<const uint2*>(kb);
                const float ge_tl = s_ge[tl];
                __nv_bfloat16 ke[4] = {f2bf_u(k0 * ge_tl), f2bf_u(k1 * ge_tl), f2bf_u(k2 * ge_tl), f2bf_u(k3 * ge_tl)};
                *reinterpret_cast<uint2*>(ws_Kend + idx * 128 + lane * 4) = *reinterpret_cast<const uint2*>(ke);
                if (lane == 0) {
                    s_beta[idx] = sigmoid_f(bf2f_u(row[B_OFF + h * 3 + u]));
                    s_kinv[idx] = kinv;
                }
            } else {
                *reinterpret_cast<uint2*>(&sh.sKQ[idx][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(ws_Kend + idx * 128 + lane * 4) = make_uint2(0u, 0u);
                if (lane == 0) { s_beta[idx] = 0.f; s_kinv[idx] = 0.f; }
            }
        } else {
            const int ql = idx - 48;
            if (ql < tc) {
                const __nv_bfloat16* row = fused + (size_t)(t0 + ql) * FUSED_STRIDE;
                const float4 qv = ld_bf16x4(row + Q_OFF + h * 128 + lane * 4);
                const float qinv = rsqrtf(wsum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + 1e-6f) * q_scale;
                __nv_bfloat16 qb[4] = {f2bf_u(qv.x * qinv), f2bf_u(qv.y * qinv), f2bf_u(qv.z * qinv), f2bf_u(qv.w * qinv)};
                const uint2 qpack = *reinterpret_cast<const uint2*>(qb);
                *reinterpret_cast<uint2*>(&sh.sKQ[idx][lane * 4]) = qpack;
                *reinterpret_cast<uint2*>(&sQ_save[ql][lane * 4]) = qpack;
            } else {
                *reinterpret_cast<uint2*>(&sh.sKQ[idx][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sQ_save[ql][lane * 4]) = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    // 2. BF16 WMMA Gram 行列: 非上三角 9 タイル (16x16) のみ計算
    static constexpr uint8_t kTiles[9][2] = {
        {0,0},
        {1,0}, {1,1},
        {2,0}, {2,1}, {2,2},
        {3,0}, {3,1}, {3,2}
    };
    for (int ti = wid; ti < 9; ti += 4) {
        const int m0 = (int)kTiles[ti][0] * 16;
        const int n0 = (int)kTiles[ti][1] * 16;
        gdp_f32x8_t acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const gdp_bf16x8_t a = gdp_ld_bf16x8(&sh.sKQ[m0 + l_row][k0 + l_hk]);
            const gdp_bf16x8_t b = gdp_ld_bf16x8(&sh.sKQ[n0 + l_row][k0 + l_hk]);
            acc = gdp_wmma_bf16(a, b, acc);
        }
        const int col = n0 + l_row;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = m0 + hi * 8 + i;
            float val = 0.f;
            if (row < 48) {
                if (col < row) val = s_beta[row] * s_gr[row / 3][col / 3] * acc[i];
            } else {
                const int q = row - 48;
                if (col < 3 * (q + 1)) val = s_gr[q][col / 3] * acc[i];
            }
            sG[row][col] = val;
        }
    }
    __syncthreads();

    // 3. 並列 FP32 前進代入: U_0[48,64] と O_0[16,64]
    if (tid < 64) {
        const int dv = tid;
        for (int i = 0; i < mc; ++i) {
            const int tl = i / 3;
            const int u = i - tl * 3;
            float v = s_beta[i] * bf2f_u(fused[(size_t)(t0 + tl) * FUSED_STRIDE + V_OFF + (h * 3 + u) * 64 + dv]);
            for (int j = 0; j < i; ++j) v = fmaf(-sG[i][j], sh.sW[j][dv], v);
            sh.sW[i][dv] = v;
            ws_U0[i * 64 + dv] = f2bf_u(v);
        }
        for (int i = mc; i < 48; ++i) ws_U0[i * 64 + dv] = f2bf_u(0.f);
        for (int q = 0; q < tc; ++q) {
            float o = 0.f;
            const int jend = 3 * (q + 1);
            for (int j = 0; j < jend; ++j) o = fmaf(sG[48 + q][j], sh.sW[j][dv], o);
            ws_O0[q * 64 + dv] = f2bf_u(o);
        }
    }
    __syncthreads();

    // 4. 並列 FP32 前進代入: W[48,128] と Q_eff[16,128]
    {
        const int dk = tid;
        for (int i = 0; i < mc; ++i) {
            const int tl = i / 3;
            const int u = i - tl * 3;
            const float kn = bf2f_u(fused[(size_t)(t0 + tl) * FUSED_STRIDE + K_OFF + (h * 3 + u) * 128 + dk]) * s_kinv[i];
            float w = s_beta[i] * s_gp[tl] * kn;
            for (int j = 0; j < i; ++j) w = fmaf(-sG[i][j], sh.sW[j][dk], w);
            sh.sW[i][dk] = w;
            ws_W[i * 128 + dk] = f2bf_u(w);
        }
        for (int i = mc; i < 48; ++i) ws_W[i * 128 + dk] = f2bf_u(0.f);
        for (int q = 0; q < tc; ++q) {
            float qe = s_gp[q] * bf2f_u(sQ_save[q][dk]);
            const int jend = 3 * (q + 1);
            for (int j = 0; j < jend; ++j) qe = fmaf(-sG[48 + q][j], sh.sW[j][dk], qe);
            ws_Qeff[q * 128 + dk] = f2bf_u(qe);
        }
        for (int q = tc; q < 16; ++q) ws_Qeff[q * 128 + dk] = f2bf_u(0.f);
    }
    if (tid == 0) *ws_gtot = s_gp[tc - 1];
#else
    (void)fused; (void)A_log; (void)dt_bias; (void)ws_base; (void)t_base; (void)T; (void)H; (void)decay_lower_bound;
#endif
}

// Stage 2: RDNA4 BF16 WMMA チャンク状態スキャン (grid(H, 4), dv=16 行/ブロック, 128 threads)
__global__ void __launch_bounds__(128, 2) k_gdp_wy_scan_c16_gfx12(
    const uint8_t* __restrict__ ws_base,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out,
    int t_base, int T, int sub_chunks, int H) {
#if defined(__GFX12__)
    const int h = blockIdx.x;
    const int dv0 = blockIdx.y * 16;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l_row = lane & 15;
    const int hi = lane >> 4;
    const int l_hk = hi * 8;

    __shared__ union {
        __align__(16) __nv_bfloat16 sMat[64][136]; // W[48,128] + Qeff[16,128] (17.4 KiB)
        __align__(16) __nv_bfloat16 sKt[128][56];  // K_end^T[128,48] padded to 56 (14.3 KiB)
    } ubuf;
    __shared__ __align__(16) __nv_bfloat16 sS[16][136]; // S[dv0..dv0+15][0..127] BF16 ミラー (4.35 KiB)
    __shared__ __align__(16) __nv_bfloat16 sU[16][56];  // U[16,48] padded to 56 (1.79 KiB)

    float* head_state = ssm_state + (size_t)h * 64 * 128;
    // 永続状態 S^T[128,16]: 各 warp が dk = wid*32 + t*16 + hi*8 + i, dvc = l_row を保持
    gdp_f32x8_t st_acc[2];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dk_base = wid * 32 + t * 16 + hi * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = head_state[(size_t)(dv0 + l_row) * 128 + dk_base + i];
            st_acc[t][i] = v;
            sS[l_row][dk_base + i] = f2bf_u(v);
        }
    }
    __syncthreads();

    for (int ch = 0; ch < sub_chunks; ++ch) {
        const int t0 = t_base + ch * 16;
        const int tc = min(16, T - t0);
        const int mc = tc * 3;
        const uint8_t* cws = ws_base + ((size_t)ch * H + h) * HIP_WY_CHUNK_BYTES;
        const __nv_bfloat16* ws_W    = reinterpret_cast<const __nv_bfloat16*>(cws + HIP_WY_W_OFF);
        const __nv_bfloat16* ws_Kend = reinterpret_cast<const __nv_bfloat16*>(cws + HIP_WY_KEND_OFF);
        const __nv_bfloat16* ws_Qeff = reinterpret_cast<const __nv_bfloat16*>(cws + HIP_WY_QEFF_OFF);
        const __nv_bfloat16* ws_U0   = reinterpret_cast<const __nv_bfloat16*>(cws + HIP_WY_U0_OFF);
        const __nv_bfloat16* ws_O0   = reinterpret_cast<const __nv_bfloat16*>(cws + HIP_WY_O0_OFF);
        const float g_tot            = *reinterpret_cast<const float*>(cws + HIP_WY_GTOT_OFF);

        // 1. W[48,128] + Q_eff[16,128] -> sMat[0..63]
        for (int row = wid; row < 64; row += 4) {
            const __nv_bfloat16* src = (row < 48) ? (ws_W + row * 128 + lane * 4) : (ws_Qeff + (row - 48) * 128 + lane * 4);
            *reinterpret_cast<uint2*>(&ubuf.sMat[row][lane * 4]) = *reinterpret_cast<const uint2*>(src);
        }
        __syncthreads();

        // 2. 4-warp 対称 BF16 WMMA (8 WMMA/warp): Warps 0..2 = W @ S^T, Warp 3 = Q_eff @ S^T
        const int m0 = wid * 16;
        gdp_f32x8_t d0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            const gdp_bf16x8_t a = gdp_ld_bf16x8(&ubuf.sMat[m0 + l_row][k0 + l_hk]);
            const gdp_bf16x8_t b = gdp_ld_bf16x8(&sS[l_row][k0 + l_hk]);
            d0 = gdp_wmma_bf16(a, b, d0);
        }

        if (wid == 3) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int q = hi * 8 + i;
                if (q < tc) {
                    const size_t ob = ((size_t)(t0 + q) * H + h) * 64 + dv0 + l_row;
                    out[ob] = f2bf_u(bf2f_u(ws_O0[q * 64 + dv0 + l_row]) + d0[i]);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int m = m0 + hi * 8 + i;
                sU[l_row][m] = (m < mc) ? f2bf_u(bf2f_u(ws_U0[m * 64 + dv0 + l_row]) - d0[i]) : f2bf_u(0.f);
            }
        }
        __syncthreads();

        // 3. K_end[48,128] を転置しつつ sKt[128,48] へロード (グローバルロードは完全コアレス)
        for (int m = wid; m < 48; m += 4) {
            const uint2 v = *reinterpret_cast<const uint2*>(ws_Kend + m * 128 + lane * 4);
            const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&v);
            const int dk = lane * 4;
            ubuf.sKt[dk + 0][m] = vp[0];
            ubuf.sKt[dk + 1][m] = vp[1];
            ubuf.sKt[dk + 2][m] = vp[2];
            ubuf.sKt[dk + 3][m] = vp[3];
        }
        __syncthreads();

        // 4. Rank-48 BF16 WMMA 状態更新: S^T = g_tot * S^T + K_end^T @ U^T (わずか 6 WMMA/warp!)
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) st_acc[t][i] *= g_tot;
        }
        #pragma unroll
        for (int k0 = 0; k0 < 48; k0 += 16) {
            const gdp_bf16x8_t b  = gdp_ld_bf16x8(&sU[l_row][k0 + l_hk]);
            const gdp_bf16x8_t a0 = gdp_ld_bf16x8(&ubuf.sKt[wid * 32 + 0  + l_row][k0 + l_hk]);
            const gdp_bf16x8_t a1 = gdp_ld_bf16x8(&ubuf.sKt[wid * 32 + 16 + l_row][k0 + l_hk]);
            __builtin_amdgcn_s_setprio(1);
            st_acc[0] = gdp_wmma_bf16(a0, b, st_acc[0]);
            st_acc[1] = gdp_wmma_bf16(a1, b, st_acc[1]);
            __builtin_amdgcn_s_setprio(0);
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dk_base = wid * 32 + t * 16 + hi * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sS[l_row][dk_base + i] = f2bf_u(st_acc[t][i]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dk_base = wid * 32 + t * 16 + hi * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            head_state[(size_t)(dv0 + l_row) * 128 + dk_base + i] = st_acc[t][i];
        }
    }
#else
    (void)ws_base; (void)ssm_state; (void)out; (void)t_base; (void)T; (void)sub_chunks; (void)H;
#endif
}

// オンデマンド最小ワークスペース (sub_chunks=32 で 512 トークン分 ≈ 28.3 MiB のみ)
static uint8_t* g_hip_wy_ws[16] = {};
static size_t g_hip_wy_ws_bytes[16] = {};

static bool launch_gdp_wy_gfx12(
    const __nv_bfloat16* d_fused, const float* A_log, const float* dt_bias,
    float* ssm, __nv_bfloat16* d_o, int T, int H, float decay_lower_bound, cudaStream_t st) {
    if (T < 32 || hip_grouped_arch_gen() != 12) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 15;
    const int n_chunks = (T + 15) / 16;
    const int want_sub = std::min(n_chunks, 32);
    const size_t need = (size_t)want_sub * (size_t)H * HIP_WY_CHUNK_BYTES;
    if (need > g_hip_wy_ws_bytes[dev]) {
        if (g_hip_wy_ws[dev]) { cudaFree(g_hip_wy_ws[dev]); g_hip_wy_ws[dev] = nullptr; g_hip_wy_ws_bytes[dev] = 0; }
        size_t alloc_b = (size_t)32 * (size_t)H * HIP_WY_CHUNK_BYTES;
        if (cudaMalloc(&g_hip_wy_ws[dev], alloc_b) != cudaSuccess) {
            (void)cudaGetLastError();
            alloc_b = (size_t)8 * (size_t)H * HIP_WY_CHUNK_BYTES;
            if (cudaMalloc(&g_hip_wy_ws[dev], alloc_b) != cudaSuccess) {
                (void)cudaGetLastError();
                return false;
            }
        }
        g_hip_wy_ws_bytes[dev] = alloc_b;
    }
    const int max_sub_ch = (int)(g_hip_wy_ws_bytes[dev] / ((size_t)H * HIP_WY_CHUNK_BYTES));
    if (max_sub_ch < 4) return false;
    for (int ch0 = 0; ch0 < n_chunks; ch0 += max_sub_ch) {
        const int sc = std::min(max_sub_ch, n_chunks - ch0);
        const int t_base = ch0 * 16;
        k_gdp_wy_prep_c16_gfx12<<<dim3(sc, H), 128, 0, st>>>(d_fused, A_log, dt_bias, g_hip_wy_ws[dev], t_base, T, H, decay_lower_bound);
        k_gdp_wy_scan_c16_gfx12<<<dim3(H, 4), 128, 0, st>>>(g_hip_wy_ws[dev], ssm, d_o, t_base, T, sc, H);
    }
    return true;
}
