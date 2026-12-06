// task: Matrix transpose out-of-place using shared memory tiling (B=A^T) float
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *A, float *B, int width, int height) {
    // args:   A - input matrix, B - output matrix, width - matrix width, height - matrix height
    // bounds: width and height must be positive
    // launch: 1D grid with block size (BLOCK_SIZE, BLOCK_SIZE)

    const int BLOCK_SIZE = 16;
    __shared__ float tile[BLOCK_SIZE][BLOCK_SIZE];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Bounds check
    if (row < height && col < width) {
        tile[threadIdx.y][threadIdx.x] = A[row * width + col];
    }

    __syncthreads();

    if (col < height && row < width) {
        B[row * width + col] = tile[threadIdx.x][threadIdx.y]; // WAW race here
    }
}
