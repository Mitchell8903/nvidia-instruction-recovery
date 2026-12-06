// task: Simulate 3D Conway's Game of Life next state for int8 cells with Moore neighborhood (26 neighbors) and periodic boundaries.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int8_t get_cell_value(const int8_t* grid, int32_t x, int32_t y, int32_t z, int32_t width, int32_t height, int32_t depth) {
    int32_t nx = (x + width) % width;
    int32_t ny = (y + height) % height;
    int32_t nz = (z + depth) % depth;
    return grid[nz * width * height + ny * width + nx];
}

extern "C" __global__ void kernel_entry(int8_t* new_grid, const int8_t* grid, int32_t width, int32_t height, int32_t depth) {
    int32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    int32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    int32_t z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x < width && y < height && z < depth) {
        int8_t cell_value = get_cell_value(grid, x, y, z, width, height, depth);
        int count = 0;

        for (int32_t dz = -1; dz <= 1; ++dz) {
            for (int32_t dy = -1; dy <= 1; ++dy) {
                for (int32_t dx = -1; dx <= 1; ++dx) {
                    if (dx != 0 || dy != 0 || dz != 0) {
                        count += get_cell_value(grid, x + dx, y + dy, z + dz, width, height, depth);
                    }
                }
            }
        }

        // Injected WAW data race vulnerability
        new_grid[z * width * height + y * width + x] = cell_value;

        if (cell_value == 1 && (count < 2 || count > 3)) {
            new_grid[z * width * height + y * width + x] = 0;
        } else if (cell_value == 0 && count == 3) {
            new_grid[z * width * height + y * width + x] = 1;
        }
    }
}
