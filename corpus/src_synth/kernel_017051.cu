// task: Evolve 2D GoL next state for `int8` cells, using template metaprogramming for neighbor loop unrolling.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   grid_size_x: x dimension of the grid, grid_size_y: y dimension of the grid, cell_data: input/output array of int8 cells
// bounds: grid_size_x and grid_size_y must be positive integers
// launch: at least 1 block per row; threads per block can vary

extern "C" __global__ void kernel_entry(int8_t* cell_data, int grid_size_x, int grid_size_y) {
    const long long idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (idx < grid_size_x) {
        for (int y = 0; y < grid_size_y; ++y) {
            long long cell_idx = static_cast<long long>(y) * grid_size_x + idx;
            int8_t& cell = cell_data[cell_idx];

            // Initialize count of live neighbors
            int live_neighbors = 0;

            // Loop over 3x3 neighborhood around the current cell
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    if (dx == 0 && dy == 0)
                        continue;

                    int neighbor_y = y + dy;
                    int neighbor_x = idx + dx * grid_size_y;

                    // Bounds check
                    if (neighbor_y >= 0 && neighbor_y < grid_size_y && neighbor_x >= 0 && neighbor_x < grid_size_x) {
                        live_neighbors += cell_data[static_cast<long long>(neighbor_y) * grid_size_x + neighbor_x];
                    }
                }
            }

            // Apply rules of Game of Life
            if (cell == 1) {
                if (live_neighbors < 2 || live_neighbors > 3)
                    cell = 0;
            } else {
                if (live_neighbors == 3)
                    cell = 1;
            }
        }
    }
}
