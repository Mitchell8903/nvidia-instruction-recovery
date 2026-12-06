// task: Pack 128-bit aHash from 16x16 boolean array using __byte_perm for efficient byte reordering
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(bool* input, char* output) {
    const int width = 16;
    const int height = 16;
    const int total_elements = width * height;

    // Thread index in the block
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;

    if (tid >= total_elements) return;

    // Calculate row and column indices
    const int row = tid / width;
    const int col = tid % width;

    // Initialize a 128-bit value
    unsigned long long val = 0;

    // Read the boolean array
    bool pixel = input[tid];

    // Use __byte_perm to reorder bytes as needed
    char packed_byte = __byte_perm((char)(val >> 56), (char)(val >> 40), (char)(val >> 24));

    // Pack the boolean into a byte
    if (pixel) {
        val |= 1ULL << (col & 7);
    }

    // Store the packed byte in the output array
    output[row * width / 8 + col / 8] = packed_byte;
}
