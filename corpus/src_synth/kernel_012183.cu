// task: Cardinality of a sparse int set.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to the array of integers
// bounds: input is a valid pointer to at least size elements
// launch: grid-stride loop, block size must be 1 or greater

__device__ int safe_add(int a, int b) {
    long long sum = (long long)a + b;
    return (int)(sum < INT_MAX ? sum : INT_MAX);
}

extern "C" __global__ void kernel_entry(const int* input, int size, int* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    const int value = input[idx];
    if (value != 0) {
        atomicAdd(output, 1);
    }
}
