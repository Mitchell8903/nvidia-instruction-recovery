// task: Simulate 3D Conway's Game of Life next state for `int8` cells, using a lookup table for rule application in shared memory.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   gridDim.x, blockDim.x, gridDim.y, blockDim.y, gridDim.z, blockDim.z, inputGrid, outputGrid, ruleTable
// bounds: gridDim and blockDim must be powers of two for efficient indexing.
// launch: 1D grid with linear block size

extern "C" __global__ void kernel_entry(
    int gridDimX, int blockDimX, 
    int gridDimY, int blockDimY, 
    int gridDimZ, int blockDimZ, 
    const char* inputGrid, char* outputGrid, 
    const short* ruleTable)
{
    // Calculate global index
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;
    long long z = blockIdx.z * blockDimZ + threadIdx.z;

    // Bounds check
    if (x >= gridDimX || y >= gridDimY || z >= gridDimZ) return;

    // Shared memory for the neighborhood
    __shared__ char sharedGrid[32][32][32];

    // Load the current cell and its neighbors into shared memory
    long long linearIdx = x + y * blockDimX + z * blockDimX * blockDimY;
    int8_t currentCell = inputGrid[linearIdx];
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dz = -1; dz <= 1; ++dz) {
                int sx = x + dx;
                int sy = y + dy;
                int sz = z + dz;
                if (sx >= gridDimX || sy >= gridDimY || sz >= gridDimZ) {
                    sharedGrid[dx+2][dy+2][dz+2] = 0; // Boundary condition
                } else {
                    sharedGrid[dx+2][dy+2][dz+2] = inputGrid[sx + sy * blockDimX + sz * blockDimX * blockDimY];
                }
            }
        }
    }

    __syncthreads();

    // Apply the rule table to determine the next state
    int8_t nextState = ruleTable[(currentCell << 5) | (sharedGrid[0][1][1] << 4)
                                  | (sharedGrid[1][0][1] << 3) | (sharedGrid[1][2][1] << 2)
                                  | (sharedGrid[2][1][1] << 1) | sharedGrid[1][1][0]];

    // Write the next state to output
    outputGrid[linearIdx] = nextState;
}
