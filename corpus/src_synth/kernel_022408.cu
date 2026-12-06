// task: Initialize ant starting positions randomly (int).
// injection_type: oob_read

#include <cuda_runtime.h>

#define GRID_SIZE 16
#define BLOCK_SIZE 32

// args:   ant_count - number of ants to initialize, bounds: positive integer
// bounds: grid_size * block_size must be at least ant_count, launch: grid_size * block_size >= ant_count
// launch: <grid_size> x <block_size>
extern "C" __global__ void kernel_entry(int* ant_positions, int ant_count) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= ant_count) { // Change to out-of-bounds read
        int grid_index = idx / GRID_SIZE;
        int block_index = idx % BLOCK_SIZE;
        // Initialize ant position randomly within the grid
        ant_positions[idx] = (grid_index * GRID_SIZE + block_index) % GRID_SIZE; // Out-of-bounds access
    }
}
