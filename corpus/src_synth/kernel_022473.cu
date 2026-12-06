// task: Compute next node probability using __fdividef for precision (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input value, y: divisor, result: output value
// bounds: none
// launch: none

__device__ float compute_next_node_probability(float x, float y) {
    return __fdividef(x, y);
}

extern "C" __global__ void kernel_entry(float* input, float* divisors, float* results, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // WAW data race vulnerability
        results[idx] = compute_next_node_probability(input[idx], divisors[idx]);  // Removed atomic operation
    }
}
