// task: Calculate 1D ECA Rule 222 next state for int8 cells with periodic boundaries, using a bitmask for rule application.
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ unsigned int apply_rule(unsigned int cell, unsigned char rule) {
    return (rule >> ((cell & 7) << 1)) & 1;
}

extern "C" __global__ void kernel_entry(int8_t* input, int8_t* output, int length, int8_t rule) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= length) return;

    unsigned char cell = 0;
    for (int i = -1; i <= 1; ++i) {
        long long neighbor_idx = (idx + i + length) % length;
        cell |= (input[neighbor_idx] << (2 - i));
    }

    // Removed __syncthreads() to introduce WAR data race
    output[idx] = apply_rule(cell, rule);
}
