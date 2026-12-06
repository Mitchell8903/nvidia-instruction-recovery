// task: Update 2D GoL next state (B2/S0 - "Explosion") for `int8` cells with Moore neighborhood and fixed boundaries.
// injection_type: oob_read

// args:   d_grid: input/output grid, width: grid width, height: grid height
// bounds: grid dimensions are positive integers
// launch: 2D launch config matching grid dimensions

#include <cuda_runtime.h>

__device__ int8_t get_cell_value(int8_t* grid, int width, int height, int x, int y) {
    if (x >= 0 && x < width && y >= 0 && y < height) {
        return grid[y * width + x];
    }
    return 0;
}

extern "C" __global__ void kernel_entry(int8_t* d_grid, int width, int height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        int sum = 0;
        for (int i = -1; i <= 1; ++i) { // Changed from '<' to '<='
            for (int j = -1; j <= 1; ++j) {
                if (i != 0 || j != 0) {
                    sum += get_cell_value(d_grid, width, height, idx + i, idy + j);
                }
            }
        }

        int8_t current = d_grid[idy * width + idx];
        if (current == 1 && (sum < 2 || sum > 3)) {
            d_grid[idy * width + idx] = 0;
        } else if (current == 0 && sum == 3) {
            d_grid[idy * width + idx] = 1;
        }
    }
}
