// task: Compute 2D GoL next state (B1/S12) for `int8` cells with Moore neighborhood and periodic boundaries ("Mazectric").
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   d_cells: Input grid of cells, d_next: Output grid for next state, width: Width of the grid, height: Height of the grid
// bounds: Grid dimensions are positive integers.
// launch: Launch with 2D blocks and grids that match the grid dimensions.

extern "C" __global__ void kernel_entry(int8_t* d_cells, int8_t* d_next, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int8_t cell = d_cells[y * width + x];
    int live_neighbors = 0;

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = (x + dx + width) % width;
            int ny = (y + dy + height) % height;
            live_neighbors += d_cells[ny * width + nx];
        }
    }

    __syncthreads(); // Removed synchronization barrier

    int8_t next_cell;
    if (cell == 1) {
        next_cell = (live_neighbors == 1) ? 1 : 0;
    } else {
        next_cell = (live_neighbors == 2) ? 1 : 0;
    }

    d_next[y * width + x] = next_cell; // Race condition here
}
