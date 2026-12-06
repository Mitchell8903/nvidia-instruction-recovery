// task: Generate uniform float numbers (Lagged Fibonacci Generator) using shared memory for state.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   seed: int - initial seed value
// bounds: none
// launch: grid stride loop, no bounds check needed

__device__ float lagged_fibonacci(int seed) {
    static __shared__ int state[128];
    unsigned tid = threadIdx.x;
    int idx = tid % 128;

    // Initialize shared memory
    if (tid < 128) {
        state[idx] = seed + idx;
    }
    // Removed the __syncthreads() here

    // Lagged Fibonacci Generator
    float result;
    if (idx < 64) {
        result = state[(idx + 30) % 128] * 0.1f + state[(idx + 90) % 128] * 0.9f;
    } else {
        result = state[(idx + 20) % 128] * 0.5f + state[(idx + 40) % 128] * 0.5f;
    }
    return result;
}

extern "C" __global__ void kernel_entry(int seed, float* output) {
    unsigned tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;

    // Generate uniform float numbers using Lagged Fibonacci Generator
    output[idx] = lagged_fibonacci(seed);
}
