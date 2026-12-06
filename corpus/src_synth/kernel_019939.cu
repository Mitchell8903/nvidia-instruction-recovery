// task: Transpose a small shared memory tile (half).
// injection_type: oob_read

#include <cuda_runtime.h>

#define TILE_WIDTH 16

__device__ float dotProduct(float* x, float* y) {
    __shared__ float sX[TILE_WIDTH];
    __shared__ float sY[TILE_WIDTH];

    int tid = threadIdx.x;
    sX[tid] = x[tid];
    sY[tid] = y[tid];
    __syncthreads();

    float sum = 0.0f;
    for (int i = 0; i < TILE_WIDTH; ++i) {
        sum += sX[i] * sY[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* x, float* y, int n) {
    int tid = threadIdx.x;
    int bid = blockIdx.x;

    if (tid < n) {
        __shared__ float tile[TILE_WIDTH][TILE_WIDTH];
        int row = tid / TILE_WIDTH;
        int col = tid % TILE_WIDTH;

        tile[row][col] = x[bid * TILE_WIDTH + row];  // Original line
        // tile[row][col] = x[bid * TILE_WIDTH + row + 1];  // Injected out-of-bounds read
        __syncthreads();

        for (int j = 0; j < TILE_WIDTH; ++j) {
            y[bid * TILE_WIDTH + j] = tile[j][row];
        }
    }
}
