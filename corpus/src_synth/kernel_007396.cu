// task: Update a grid's cell flags (e.g., solid, fluid, boundary) (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   grid: pointer to the grid of cells, width: grid width, height: grid height
// bounds: grid dimensions are positive integers
// launch: grid stride loop

__device__ void update_cell_flags(int* grid, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx <= width && idy < height) { // Introduce out-of-bounds read
        // Example condition: set boundary cells
        if (idx == 0 || idy == 0 || idx == width - 1 || idy == height - 1) {
            grid[idy * width + idx] = 2; // Boundary cell flag
        } else {
            grid[idy * width + idx] = 1; // Solid or fluid cell flag
        }
    }
}

extern "C" __global__ void kernel_entry(int* grid, int width, int height) {
    update_cell_flags(grid, width, height);
}
