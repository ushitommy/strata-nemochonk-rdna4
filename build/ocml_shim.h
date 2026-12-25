#pragma once
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)
extern "C" {
__device__ float __ocml_exp10_f32(float);
__device__ float __ocml_log_f32(float);
__device__ float __ocml_log10_f32(float);
__device__ float __ocml_log2_f32(float);
}
#endif
