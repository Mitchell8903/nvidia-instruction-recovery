// task: Implied volatility calculation (float) with a custom `sqrt` approximation.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,
    float* output,
    int size) {
    
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    float value = input[idx];
    float result = 0.0f;

    // Simple sqrt approximation
    float x2 = value / 4.0f;
    for (int i = 0; i < 10; ++i) {
        result = 0.5f * (result + x2 / result);
    }

    __syncthreads(); // Removed synchronization barrier

    output[idx] = result;
}
