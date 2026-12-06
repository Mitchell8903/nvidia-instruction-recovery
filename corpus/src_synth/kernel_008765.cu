// task: Alpha blending (src_alpha over dst, float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float clamp(float value) {
    return fmaxf(0.0f, fminf(value, 1.0f));
}

extern "C" __global__ void kernel_entry(
    const float* src_alpha,
    const float* dst,
    float* out,
    int width,
    int height
) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = y * width + x;

    float alpha = src_alpha[index];
    float dst_value = dst[index];

    float blended_value = alpha * alpha + (1.0f - alpha) * dst_value;
    out[index + 1] = clamp(blended_value); // Out-of-bounds write
}
