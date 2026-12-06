// task: Update 2D Margolus Cellular Automata next state for int8 cells using 2x2 block rules and periodic boundaries.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int8_t* grid, int8_t* nextGrid, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const int i = idx % width;
    const int j = idy % height;

    const int ni[4] = {i, (i+1)%width, j, (j+1)%height};
    const int nj[4] = {(i-1+width)%width, i%width, (j-1+height)%height, j%height};

    int8_t sum = 0;
    for (int k = 0; k < 4; ++k) {
        sum += grid[ni[k] + nj[k] * width];
    }

    // Removed __syncthreads()
    nextGrid[idx + idy * width] = (sum % 2 == 0) ? 0 : 1;
}
