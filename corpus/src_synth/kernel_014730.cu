// task: Generate uniform float numbers (LCG) to determine branching in a stochastic algorithm.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   seed: initial seed for the LCG, n: number of random numbers to generate
// bounds: seed >= 0, n > 0
// launch: one block with enough threads to generate n numbers

__device__ float lcg_next(float* state) {
    *state = (*state * 1103515245.0 + 12345.0) / (1LL << 31);
    return *state;
}

extern "C" __global__ void kernel_entry(float* output, float seed, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float state = seed + idx * 0.12345f; // Initialize state with unique value
    for (int i = 0; i < 10; ++i) { // Perform 10 iterations of LCG
        state = lcg_next(&state);
    }
    output[idx + 1] = state; // Out-of-bounds read here
}
