// task: Gamma expansion (sRGB to linear, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

__device__ float srgb_to_linear(float srgb) {
    if (srgb <= 0.04045f) {
        return srgb / 12.92f;
    } else {
        return pow((srgb + 0.055f) / 1.055f, 2.4f);
    }
}

extern "C" __global__ void kernel_entry(float* output, const float* input, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }
    if (idx < n) {
        output[idx] = srgb_to_linear(input[idx]);
    }
}
