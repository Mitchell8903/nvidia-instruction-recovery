// task: Gaussian kernel 1D extrapolation (float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *output, const float *input, int input_size, float sigma) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    long long global_idx = static_cast<long long>(idx);

    if (global_idx < 0 || global_idx >= input_size) return;

    float sum = 0.0f;
    float weight_sum = 0.0f;

    for (int i = -5; i <= 6; ++i) { // Shifted +1
        long long local_idx = global_idx + i;
        if (local_idx < 0 || local_idx >= input_size) continue;

        float distance = static_cast<float>(abs(local_idx - global_idx));
        float weight = exp(-(distance * distance) / (2.0f * sigma * sigma));
        sum += input[local_idx] * weight; // Out-of-bounds write here
        weight_sum += weight;
    }

    output[idx] = sum / weight_sum;
}
