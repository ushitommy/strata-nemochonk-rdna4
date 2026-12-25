#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <cstdio>
#include <cstdint>

using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using f32x8  = float  __attribute__((ext_vector_type(8)));

__global__ void k_test(const __bf16* A, const __bf16* B, float* D_row_lrow, float* D_row_hi) {
    const int lane = threadIdx.x & 31;
    const int l_row = lane & 15;
    const int hi = lane >> 4;
    const int l_hk = hi * 8;
    const uint4 va = *reinterpret_cast<const uint4*>(A + l_row * 16 + l_hk);
    const uint4 vb = *reinterpret_cast<const uint4*>(B + l_row * 16 + l_hk);
    const uint32_t wa[4] = {va.x, va.y, va.z, va.w};
    const uint32_t wb[4] = {vb.x, vb.y, vb.z, vb.w};
    bf16x8 a = __builtin_bit_cast(bf16x8, wa);
    bf16x8 b = __builtin_bit_cast(bf16x8, wb);
    f32x8 c = {0,0,0,0,0,0,0,0};
    f32x8 d = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
    for (int i = 0; i < 8; ++i) {
        D_row_lrow[l_row * 16 + hi * 8 + i] = d[i];
        D_row_hi[(hi * 8 + i) * 16 + l_row] = d[i];
    }
}

int main() {
    __bf16 hA[256], hB[256];
    // Set A[row=3, k=5] = 2.0, B[row=7, k=5] = 3.0 -> expect product 6.0 at (m=3, n=7)!
    for (int i = 0; i < 256; ++i) { hA[i] = (__bf16)0.0f; hB[i] = (__bf16)0.0f; }
    hA[3 * 16 + 5] = (__bf16)2.0f;
    hB[7 * 16 + 5] = (__bf16)3.0f;
    __bf16 *dA, *dB; float *dD1, *dD2;
    hipMalloc(&dA, 512); hipMalloc(&dB, 512); hipMalloc(&dD1, 1024); hipMalloc(&dD2, 1024);
    hipMemcpy(dA, hA, 512, hipMemcpyHostToDevice);
    hipMemcpy(dB, hB, 512, hipMemcpyHostToDevice);
    k_test<<<1, 32>>>(dA, dB, dD1, dD2);
    float hD1[256], hD2[256];
    hipMemcpy(hD1, dD1, 1024, hipMemcpyDeviceToHost);
    hipMemcpy(hD2, dD2, 1024, hipMemcpyDeviceToHost);
    printf("Expect 6.0 at (row=3, col=7):\n");
    for (int r = 0; r < 16; ++r) for (int c = 0; c < 16; ++c) {
        if (hD1[r*16+c] != 0.0f) printf("  D_row_lrow[m=%d, n=%d] = %.1f\n", r, c, hD1[r*16+c]);
        if (hD2[r*16+c] != 0.0f) printf("  D_row_hi  [m=%d, n=%d] = %.1f\n", r, c, hD2[r*16+c]);
    }
    return 0;
}
