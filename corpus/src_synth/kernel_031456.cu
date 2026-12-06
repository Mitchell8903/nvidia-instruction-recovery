// task: Apply a bitmask to an array of flags (int, element-wise bitwise AND)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   flags (input array of int), mask (single int), output (output array of int)
// bounds: none
// launch: grid-stride loop, one block per element

extern "C" __global__ void kernel_entry(int* flags, int mask, int* output) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(gridDim.x) * blockDim.x) return;

    // Removed __syncthreads() to introduce raw race
    output[idx] = flags[idx] & mask; // Race condition here

    __syncthreads(); // Added barrier after read to ensure consistency
}
