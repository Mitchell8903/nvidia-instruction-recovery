// task: Calculate weekly moving average demand (float, sliding window).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: float* - input array of demand data
// bounds: input is at least 7 elements long
// launch: grid size = 1, block size >= 1
extern "C" __global__ void kernel_entry(float* output, const float* input) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 6) return; // Ensure we have at least 7 elements to calculate the moving average

    long long window_start = static_cast<long long>(idx - 6);
    long long window_end = static_cast<long long>(idx);

    float sum = 0.0f;
    for (long long i = window_start; i <= window_end; ++i) {
        sum += input[i];
    }

    // Missing __syncthreads() here
    output[idx] = sum / 7.0f;
}
