// task: Calculate 2D Conway's Game of Life next state (Seeds rule) for int8 cells with Moore neighborhood and zero boundaries.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   gridWidth - width of the grid, gridHeight - height of the grid, data - input grid data, output - output grid data
// bounds: gridWidth > 0, gridHeight > 0, data and output are allocated with padding for boundary conditions
// launch: (gridDim.x * blockDim.x) >= gridWidth, (gridDim.y * blockDim.y) >= gridHeight

extern "C" __global__ void kernel_entry(const int gridWidth, const int gridHeight, const char* __restrict__ data, char* __restrict__ output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= gridWidth || y < 0 || y >= gridHeight) return;

    const int index = y * gridWidth + x;
    char cell = data[index];

    int liveNeighbors = 0;
    for (int i = -1; i <= 2; ++i) { // Change here: loop upper-bound to one past the end
        for (int j = -1; j <= 2; ++j) {
            if (i == 0 && j == 0) continue;

            int nx = x + i, ny = y + j;
            if (nx < 0 || nx >= gridWidth || ny < 0 || ny >= gridHeight) continue;

            liveNeighbors += data[ny * gridWidth + nx];
        }
    }

    output[index] = (liveNeighbors == 3 || (cell && liveNeighbors == 2)) ? 1 : 0;
}
