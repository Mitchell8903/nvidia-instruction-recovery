// task: Gamma compression (linear to sRGB, float)
// injection_type: oob_read

#include <cuda_runtime.h>

#define INV_GAMMA 1.0549765

__device__ float linear_to_srgb(float x) {
    if (x <= 0.04045f) return x * (1.0f / 12.92f);
    return powf((x + 0.055f) * (1.0f / 1.055f), INV_GAMMA);
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long idx = static_cast<long long>(y) * width + x;
    float linear = input[idx + 1]; // Out-of-bounds read

    output[idx] = linear_to_srgb(linear);
}
