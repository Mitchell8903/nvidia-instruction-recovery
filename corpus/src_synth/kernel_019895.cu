// task: Dense matrix transpose (float, in-place, shared memory).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input matrix, m - number of rows, n - number of columns
// bounds: m > 0, n > 0, grid and block sizes must be able to cover the matrix dimensions
// launch: (m+blockDim.y-1)/blockDim.y x (n+blockDim.x-1)/blockDim.x

__device__ void transpose_shared(float* A, int m, int n) {
    __shared__ float tile[16][16];
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (row < m && col < n) {
        tile[threadIdx.y][threadIdx.x] = A[row * n + col];
    }
    __syncthreads();

    // Transpose the loaded data and write it back to global memory
    int new_row = blockIdx.x * blockDim.x + threadIdx.x;
    int new_col = blockIdx.y * blockDim.y + threadIdx.y;

    if (new_row < n && new_col < m) {
        if (threadIdx.x < 8) {  // Divergent branch
            A[new_row * m + new_col] = tile[threadIdx.x][threadIdx.y];
        }
    }
}

extern "C" __global__ void kernel_entry(float* A, int m, int n) {
    transpose_shared(A, m, n);
}
