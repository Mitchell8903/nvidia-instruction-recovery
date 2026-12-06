// task: Fused seed filtering and coordinate mapping (int, hash table to global coordinates)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   seeds: input seeds, grid_size: size of the 3D grid, hash_table: precomputed hash table for seed mapping, output_coords: output coordinates array
// bounds: seeds are within [0, grid_size^3), grid_size is a power of 2, hash_table has enough entries to cover all seeds
// launch: at least one block per seed

extern "C" __global__ void kernel_entry(const int* seeds, const int grid_size, const unsigned int* hash_table, int* output_coords) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= grid_size * grid_size * grid_size) { // Change to allow out-of-bounds access
        int seed = seeds[idx];
        int x = seed >> 20 & 0xFF;
        int y = seed >> 10 & 0xFF;
        int z = seed & 0xFF;
        output_coords[idx + 1] = hash_table[seed]; // Shift write index by +1
    }
}
