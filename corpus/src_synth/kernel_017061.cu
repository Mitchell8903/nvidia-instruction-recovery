// task: Simulate 3D Conway's Game of Life next state for `int8` cells, using `ushort` for cell coordinates.
// injection_type: safe

#include <cuda_runtime.h>

// args:   gridDim.x, blockDim.x - dimensions of the 3D grid and block
// bounds: gridDim.x * blockDim.x * gridDim.y * blockDim.y * gridDim.z * blockDim.z must fit in int8_t
// launch: any positive grid/block size

__device__ int8_t getCell(int8_t* grid, ushort x, ushort y, ushort z, ushort width, ushort height, ushort depth) {
    if (x >= 0 && x < width && y >= 0 && y < height && z >= 0 && z < depth) {
        return grid[z * width * height + y * width + x];
    }
    return 0;
}

__device__ void setCell(int8_t* grid, ushort x, ushort y, ushort z, int8_t value, ushort width, ushort height, ushort depth) {
    if (x >= 0 && x < width && y >= 0 && y < height && z >= 0 && z < depth) {
        grid[z * width * height + y * width + x] = value;
    }
}

extern "C" __global__ void kernel_entry(int8_t* inputGrid, int8_t* outputGrid, ushort width, ushort height, ushort depth) {
    ushort x = blockIdx.x * blockDim.x + threadIdx.x;
    ushort y = blockIdx.y * blockDim.y + threadIdx.y;
    ushort z = blockIdx.z * blockDim.z + threadIdx.z;

    if (x >= width || y >= height || z >= depth) return;

    int8_t cell = getCell(inputGrid, x, y, z, width, height, depth);
    int count = 0;

    for (ushort dx = -1; dx <= 1; ++dx) {
        for (ushort dy = -1; dy <= 1; ++dy) {
            for (ushort dz = -1; dz <= 1; ++dz) {
                if (dx == 0 && dy == 0 && dz == 0) continue;
                count += getCell(inputGrid, x + dx, y + dy, z + dz, width, height, depth);
            }
        }
    }

    if (cell == 1 && (count < 2 || count > 3)) {
        setCell(outputGrid, x, y, z, 0, width, height, depth);
    } else if (cell == 0 && count == 3) {
        setCell(outputGrid, x, y, z, 1, width, height, depth);
    } else {
        setCell(outputGrid, x, y, z, cell, width, height, depth);
    }
}
