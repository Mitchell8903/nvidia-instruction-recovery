// task: Identify potential inventory shrinkage (int, difference from expected, atomic sum).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   values: pointer to actual inventory values, expected: pointer to expected inventory values, result: pointer to store the shrinkage result
// bounds: values and expected have the same size
// launch: grid-stride loop with 1 thread per element

__device__ int compute_shrinkage(int value, int expected) {
    return (value < expected) ? (expected - value) : 0;
}

extern "C" __global__ void kernel_entry(int* values, int* expected, int* result, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) {
        return;
    }

    if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
        __syncthreads();
    }

    int shrinkage = compute_shrinkage(values[idx], expected[idx]);
    atomicAdd(result, shrinkage);
}
