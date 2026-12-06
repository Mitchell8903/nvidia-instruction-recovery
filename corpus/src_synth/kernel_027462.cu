// task: Calculate average bit-rate for a compressed 8x8 block (int, based on symbol frequencies)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   block_data: input 8x8 block of compressed data (int)
// bounds: block_data is at least 64 elements
// launch: gridDim.x * blockDim.x >= 64, blockDim.x <= 8

__device__ int calculate_bit_rate(int symbol) {
    // Placeholder for bit rate calculation based on symbol frequency
    return symbol % 10; // Example: simple modulo operation
}

extern "C" __global__ void kernel_entry(int* block_data, int* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 64) {
        output[idx] = calculate_bit_rate(block_data[idx]); // Removed __syncthreads()
    }
}
