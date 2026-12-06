// task: Crossover neural network topology (e.g., number of hidden nodes).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data -> Pointer to input data array
// bounds: input_size must be a positive multiple of blockDim.x * gridDim.x
// launch: Grid size and block size should be chosen such that input_size is exactly divisible by (blockDim.x * gridDim.x)
extern "C" __global__ void kernel_entry(const float* input_data, float* output_data, int input_size) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= input_size) return;

    // Example operation: simple element-wise multiplication
    output_data[tid] = input_data[tid] * 2.0f;  // OOB READ: input_data[tid + 1]
}
