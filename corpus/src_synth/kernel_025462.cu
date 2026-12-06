// task: Initialize biases to zeros (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* biases, int num_biases) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_biases) {
        biases[idx] = 0.0f; // Remove the write operation
    }
    __syncthreads(); // Add a synchronization barrier here
}
