// task: Update 2D GoL next state (B368/S245 - "Stains") for `int8` cells with Moore neighborhood and fixed boundaries.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   *grid:    Pointer to input grid
// bounds: grid is 2D int8 array of size width x height
// launch: Grid stride loop, block size (16, 16), fixed boundaries

__device__ __forceinline__ char32_t getCell(int8_t* grid, int width, int x, int y) {
    return *((char32_t*)((char*)grid + ((y * width + x) / 4) * sizeof(char)));
}

__device__ __forceinline__ void setCell(int8_t* grid, int width, int x, int y, char32_t cell) {
    *((char32_t*)((char*)grid + ((y * width + x) / 4) * sizeof(char))) = cell;
}

extern "C" __global__ void kernel_entry(int8_t* grid, int width, int height, int8_t* outputGrid) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    char32_t cell = getCell(grid, width, x, y);
    int aliveCount = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int nx = x + i, ny = y + j;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                aliveCount += (getCell(grid, width, nx, ny) & (1 << (7 - ((nx * width + ny) % 8))));
            }
        }
    }

    int8_t nextState = (aliveCount == 3 || (aliveCount == 4 && (cell & (1 << (7 - ((x * width + y) % 8)))))) ? 1 : 0;
    setCell(outputGrid, width, x, y, nextState); // WAW data race injection
}
