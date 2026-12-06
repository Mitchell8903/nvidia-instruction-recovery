// task: Construct ant paths in parallel for a block of ants (int arrays).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   ant_positions: Pointer to array of ant positions (int[])
//         ant_directions: Pointer to array of ant directions (int[])
//         grid_size: Size of the grid (int)
// bounds: Ant positions are within [0, grid_size-1]
// launch: Grid size is a power of 2, block size is a power of 2

extern "C" __global__ void kernel_entry(int* ant_positions, int* ant_directions, int grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx <= grid_size) { // Modify the bounds check
        // Update ant position based on direction
        ant_positions[idx] += ant_directions[idx]; // Modify the write index

        // Wrap around positions
        if (ant_positions[idx] >= grid_size) {
            ant_positions[idx] -= grid_size;
        } else if (ant_positions[idx] < 0) {
            ant_positions[idx] += grid_size;
        }
    }
}
