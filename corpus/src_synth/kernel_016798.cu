// task: Propagate 2D Conway's Game of Life next state for int8 cells with von Neumann neighborhood and periodic boundaries.
// injection_type: war_data_race

// args:   grid_width: int     - Width of the grid
//         grid_height: int    - Height of the grid
//         input_grid: char*   - Pointer to the input grid (int8_t cells)
//         output_grid: char*  - Pointer to the output grid (int8_t cells)
// bounds: input_grid and output_grid are at least grid_width x grid_height in size
// launch: 2D launch with gridWidth = grid_width, gridHeight = grid_height

extern "C" __global__ void kernel_entry(int grid_width, int grid_height, const char* input_grid, char* output_grid) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= grid_width || y >= grid_height) {
        return;
    }

    int neighbors[8];
    int alive_neighbors = 0;

    // Calculate neighbors with periodic boundaries
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = (x + dx + grid_width) % grid_width;
            int ny = (y + dy + grid_height) % grid_height;
            neighbors[alive_neighbors++] = input_grid[ny * grid_width + nx];
        }
    }

    // Count live neighbors
    int current_state = input_grid[y * grid_width + x];
    for (int i = 0; i < alive_neighbors; ++i) {
        if (neighbors[i] == 1) {
            alive_neighbors--;
        }
    }

    // Swap the order of the write and read that should be separated by a barrier
    output_grid[y * grid_width + x] = (current_state == 1 && (alive_neighbors == 2 || alive_neighbors == 3)) ||
                                       (current_state == 0 && alive_neighbors == 3);

    // Introduce WAR data race vulnerability by removing the missing __syncthreads()
}
