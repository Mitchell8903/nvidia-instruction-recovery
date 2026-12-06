// task: Hierarchical: Check consistency of linkage results for float data
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    // Example operation: check consistency of linkage results
    float value = input[idx];
    output[idx] = value;  // Just copying for demonstration

    __syncthreads();  // Ensure all threads have completed their operations before continuing
}
