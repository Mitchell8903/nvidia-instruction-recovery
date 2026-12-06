// task: Evaluate AGV paths (int, collision detection, path planning, bitwise flags).
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* grid, int gridWidth, int gridHeight, char* path, int pathLength, short* flags) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridWidth || y >= gridHeight) return;

    __shared__ int sharedGrid[16][16];

    // Load grid into shared memory
    int localX = threadIdx.x % 16;
    int localY = threadIdx.y % 16;
    sharedGrid[localY][localX] = (y < gridHeight && x < gridWidth) ? grid[y * gridWidth + x] : 0;

    // Check for collisions and update path
    if (localX > 0 && localY > 0) {
        int currentCell = sharedGrid[localY][localX];
        int leftCell = sharedGrid[localY][localX - 1];
        int upCell = sharedGrid[localY - 1][localX];

        if (currentCell != 0 && (leftCell == 0 || upCell == 0)) {
            path[(y * gridWidth + x) / sizeof(char)] |= 0x01; // Set collision flag
        }
    }

    // Update flags based on path
    if (localX > 0 && localY > 0) {
        int currentCell = sharedGrid[localY][localX];
        if (currentCell != 0 && (path[(y * gridWidth + x) / sizeof(char)] & 0x01)) {
            flags[y * gridWidth / sizeof(short) + x] |= 0x01; // Set collision flag in shared memory
        }
    }

    // Remove this __syncthreads()
    // __syncthreads();

    // Write back updated flags to global memory
    if (localX > 0 && localY > 0) {
        flags[y * gridWidth / sizeof(short) + x] = __shfl_sync(0xFFFFFFFF, flags[y * gridWidth / sizeof(short) + x], 0);
    }
}
