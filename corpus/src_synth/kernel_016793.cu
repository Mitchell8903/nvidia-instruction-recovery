// task: Compute 2D Conway's Game of Life next state for int8 cells with Moore neighborhood and periodic boundaries.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   grid_width, grid_height, in_cells (input), out_cells (output)
// bounds: 0 <= x < grid_width, 0 <= y < grid_height
// launch: threads per block = [16, 16], blocks per grid = [grid_width/16 + 1, grid_height/16 + 1]

extern "C" __global__ void kernel_entry(int grid_width, int grid_height, const signed char* in_cells, signed char* out_cells) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= grid_width || y >= grid_height) return;

    int alive_neighbors = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;
            int nx = (x + dx + grid_width) % grid_width;
            int ny = (y + dy + grid_height) % grid_height;
            alive_neighbors += in_cells[ny * grid_width + nx];
        }
    }

    // Removed __syncthreads() here
    if ((in_cells[y * grid_width + x] == 1 && (alive_neighbors == 2 || alive_neighbors == 3)) ||
        (in_cells[y * grid_width + x] == 0 && alive_neighbors == 3)) {
        out_cells[y * grid_width + x] = 1;
    } else {
        out_cells[y * grid_width + x] = 0;
    }
}
