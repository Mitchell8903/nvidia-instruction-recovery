// task: Check if a bit position is set in a bitmask (uint).
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const uint *bitmask, int *result, int num_bits) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_bits) return;

    const uint bit = bitmask[tid / 32];
    const unsigned int mask = 1u << (tid % 32);
    // Removed __syncthreads()
    result[tid] = (bit & mask) != 0; // Race condition here
}
