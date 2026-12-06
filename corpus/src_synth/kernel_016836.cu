// task: Update 2D Game of Life next state with warp-level reduction for neighbor sum using `__shfl_sync`.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int getNeighborSum(int x, int y, const char* inputGrid, long long gridWidth, long long gridHeight) {
    int sum = 0;
    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            if (i == 0 && j == 0) continue;
            int nx = x + i, ny = y + j;
            if (nx >= 0 && nx < gridWidth && ny >= 0 && ny < gridHeight) {
                sum += inputGrid[ny * gridWidth + nx];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(int gridWidth, int gridHeight, const char* __restrict__ inputGrid, char* __restrict__ outputGrid) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x - 1;
    long long y = blockIdx.y * blockDim.y + threadIdx.y - 1;

    if (x < 0 || x >= gridWidth || y < 0 || y >= gridHeight) return;

    int cellState = inputGrid[y * gridWidth + x];
    int neighborSum = getNeighborSum(x, y, inputGrid, gridWidth, gridHeight);

    char nextState;
    if (cellState == 1 && (neighborSum < 2 || neighborSum > 3)) {
        nextState = 0;
    } else if (cellState == 0 && neighborSum == 3) {
        nextState = 1;
    } else {
        nextState = cellState;
    }

    // Injected WAW data race
    outputGrid[y * gridWidth + x] = cellState;  // Change to atomic operation
}
