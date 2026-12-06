// task: Perform selection and then crossover in a single kernel for float.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float select_and_crossover(float a, float b) {
    return a < b ? a : b;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Perform selection and crossover
    float selected_value = select_and_crossover(input[idx], input[idx + 1]); // OOB READ here
    output[idx] = selected_value;

    __syncthreads();
}
