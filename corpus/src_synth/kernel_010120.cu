// task: Calculate Expected Shortfall (float) by averaging returns below VaR threshold.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   returns[] - array of float returns
// bounds: returns size must be at least 1
// launch: grid-stride loop with one thread per return

__device__ float calc_expected_shortfall(float* returns, int returns_size, float var_threshold) {
    float shortfall_sum = 0.0f;
    for (int i = 0; i < returns_size; ++i) {
        if (returns[i] < var_threshold) {
            shortfall_sum += returns[i];
        }
    }
    return shortfall_sum / returns_size;
}

extern "C" __global__ void kernel_entry(float* returns, float* output, int returns_size, float var_threshold) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < returns_size) {
        float expected_shortfall = calc_expected_shortfall(returns + index, returns_size - index, var_threshold);
        // Inject WAW data race by removing atomicAdd and using a plain write
        output[0] = expected_shortfall / gridDim.x;  // Race condition here
    }
}
