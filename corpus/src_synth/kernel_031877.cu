// task: Reallocate vehicle data structures if capacity is exceeded (int)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* data, int capacity, int new_capacity) {
    // Bounds assumptions:
    // - data is a pointer to an array of integers
    // - capacity and new_capacity are non-negative integers

    // Launch contract:
    // - Each thread reallocates one element if needed

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= capacity) return;

    // Check if reallocation is needed
    if (idx < new_capacity) {
        data[idx] = data[idx];  // Reallocate or copy data if needed
    }

    __syncthreads();
}
