// task: Determine 2D Conway's Game of Life (HighLife rule) next state for int8 cells with Moore neighborhood and periodic boundaries.
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ int8_t applyHighLifeRule(int8_t cell, int count) {
    if (cell == 1) {
        return (count == 2 || count == 3);
    } else {
        return (count == 3);
    }
}

extern "C" __global__ void kernel_entry(const int8_t* __restrict__ input, int8_t* __restrict__ output, int gridWidth) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= gridWidth || y >= gridWidth) {
        return;
    }

    int count = 0;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;

            int nx = (x + dx + gridWidth) % gridWidth;
            int ny = (y + dy + gridWidth) % gridWidth;

            count += input[ny * gridWidth + nx];
        }
    }

    // Inject WAW data race vulnerability
    output[y * gridWidth + x] = threadIdx.x;  // Non-atomic write instead of atomic operation
}
