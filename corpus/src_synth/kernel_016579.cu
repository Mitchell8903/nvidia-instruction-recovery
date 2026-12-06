// task: Compute `float` lookahead for a conservative parallel DES strategy (per-thread)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* input, int n, float* output
// bounds: n > 0, input and output are valid pointers of size n
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(float* input, int n, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float result = 0.0f;
    for (int i = idx; i < n; ++i) {
        result += input[i];
    }
    // Removed __syncthreads() here to introduce WAR race
    output[idx] = result;
}
