// task: Evolve 2D GoL next state for `int8` cells using `cuda::thread_group` for thread block synchronization.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   gridWidth: width of the GoL grid (positive), gridHeight: height of the GoL grid (positive)
// bounds: gridWidth and gridHeight must be multiples of blockDim.x and blockDim.y respectively
// launch: 1D block layout with blockDim.x = blockDim.y, gridDim.x = (gridWidth + blockDim.x - 1) / blockDim.x, gridDim.y = (gridHeight + blockDim.y - 1) / blockDim.y

extern "C" __global__ void kernel_entry(int8_t* inputGrid, int8_t* outputGrid, int gridWidth, int gridHeight) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridWidth || y >= gridHeight) {
        return;
    }

    int liveNeighbors = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;

            int neighborX = x + dx;
            int neighborY = y + dy;

            // Wrap around the grid
            neighborX = (neighborX + gridWidth) % gridWidth;
            neighborY = (neighborY + gridHeight) % gridHeight;

            liveNeighbors += __ldg(&inputGrid[neighborY * gridWidth + neighborX]);  // Out-of-bounds READ here
        }
    }

    int8_t currentState = __ldg(&inputGrid[y * gridWidth + x]);

    if (currentState == 1 && (liveNeighbors < 2 || liveNeighbors > 3)) {
        outputGrid[y * gridWidth + x] = 0;
    } else if (currentState == 0 && liveNeighbors == 3) {
        outputGrid[y * gridWidth + x] = 1;
    } else {
        outputGrid[y * gridWidth + x] = currentState;
    }
}
