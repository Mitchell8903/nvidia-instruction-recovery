// task: Batched float matrix transposition for small embedding matrices
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* input,  // Pointer to the input matrix in row-major order
    float* output, // Pointer to the output matrix in column-major order
    int rows,      // Number of rows in the input matrix
    int cols       // Number of columns in the input matrix
) {
    __shared__ float shared[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        shared[threadIdx.y][threadIdx.x] = input[row * cols + col];
    }

    // Removed __syncthreads()

    if (threadIdx.x < rows && threadIdx.y < cols) {
        output[threadIdx.x * rows + threadIdx.y] = shared[threadIdx.y][threadIdx.x];
    }
}
