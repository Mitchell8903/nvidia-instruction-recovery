// task: Float 1D Bilateral filter
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float gaussian(float x, float sigma) {
    return (1.0f / (sigma * sqrt(2.0f * M_PI))) * exp(-0.5f * pow(x / sigma, 2));
}

extern "C" __global__ void kernel_entry(float* input, float* output, const float* weights, int width, int radius) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width) return;

    float sum_weight = 0.0f;
    float sum_value = 0.0f;

    for (int i = -radius; i <= radius; ++i) {
        int neighbor_idx = idx + i;
        if (neighbor_idx < 0 || neighbor_idx >= width) continue;

        float diff = input[neighbor_idx] - input[idx];
        float weight = weights[i + radius] * gaussian(diff, 1.0f);

        sum_weight += weight; // Removed __syncthreads()
        sum_value += weight * input[neighbor_idx];
    }

    output[idx] = sum_value / sum_weight;
}
