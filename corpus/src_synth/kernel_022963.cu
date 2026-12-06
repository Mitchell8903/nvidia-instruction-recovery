// task: Evaluate custom fitness (float) using shared memory to store problem-specific constants.
// injection_type: safe

#include <cuda_runtime.h>

// args:   in_data - input data array of floats
// bounds: gridDim.x * blockDim.x must be at least the size of in_data
// launch: single block, one thread per element

__device__ float custom_fitness(float a, float b) {
    return a * a + b * b;
}

extern "C" __global__ void kernel_entry(const float* in_data, float* out_data, const float* constants, int data_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= data_size) return;

    float a = in_data[idx];
    float b = constants[0]; // Example of using constants from shared memory

    out_data[idx] = custom_fitness(a, b);
}
