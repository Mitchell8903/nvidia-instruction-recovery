// task: Compute 2D GoL next state (B3/S23) for `int8` cells, with grid dimensions known at compile-time.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   gridWidth: width of the 2D grid, gridHeight: height of the 2D grid, cells: input grid cells, nextCells: output grid cells
// bounds: gridWidth > 0, gridHeight > 0
// launch: gridDim.x * blockDim.x >= gridWidth, gridDim.y * blockDim.y >= gridHeight

extern "C" __global__ void kernel_entry(const int8_t* cells, int8_t* nextCells, int gridWidth, int gridHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= gridWidth || y < 0 || y >= gridHeight) return;

    __shared__ int8_t sharedCells[32][32];
    sharedCells[threadIdx.y][threadIdx.x] = cells[y * gridWidth + x];

    const int8_t* cellPtr = &sharedCells[threadIdx.y][threadIdx.x];
    const int8_t& cell = *cellPtr;
    int liveNeighbors = 0;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            const int nx = threadIdx.x + i;
            const int ny = threadIdx.y + j;
            if (nx >= 0 && nx < 32 && ny >= 0 && ny < 32) {
                liveNeighbors += sharedCells[ny][nx] & 1;
            }
        }
    }

    // Remove the synchronization barrier to introduce WAR
    nextCells[y * gridWidth + x] = (liveNeighbors == 3 || (cell & 1 && liveNeighbors == 2)) ? (cell | 0x80) : cell;
}
