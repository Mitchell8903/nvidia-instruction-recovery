// task: Gaussian kernel 1D interpolation (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ float gaussian_kernel(float x) {
    return exp(-0.5f * x * x);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    float sum = 0.0f;
    float weight_sum = 0.0f;
    for (int i = -2; i <= 2; ++i) {
        int neighbor_idx = idx + i;
        if (neighbor_idx < 0 || neighbor_idx >= width) continue;

        float distance = abs((float)i);
        float weight = gaussian_kernel(distance);
        sum += input[neighbor_idx] * weight;
        weight_sum += weight;
    }

    output[idx] = sum / weight_sum;
}
