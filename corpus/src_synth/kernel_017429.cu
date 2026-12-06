// task: Batched 4x4 matrix multiplication using shared memory tiles (half)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix A, B - input matrix B, C - output matrix C
// bounds: A and B are 4x4 matrices, C is also a 4x4 matrix
// launch: gridDim.x * blockDim.x >= 4 and gridDim.y * blockDim.y >= 4

__device__ void mm_tile(float* A, float* B, float* C, int a_row, int b_col) {
    __shared__ float As[2][2], Bs[2][2];
    int row = threadIdx.y + a_row;
    int col = threadIdx.x + b_col;

    // Initialize shared memory
    if (threadIdx.y < 2 && threadIdx.x < 2) {
        As[threadIdx.y][threadIdx.x] = A[row * 4 + b_col + threadIdx.y * 4 + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B[(b_col / 2) * 8 + (row % 2) * 2 + threadIdx.y * 4 + threadIdx.x];
    }
    __syncthreads();

    // Perform the multiplication
    float sum = 0.0f;
    for (int k = 0; k < 2; ++k) {
        sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
    }

    // Write the result to global memory
    if (row < 4 && col < 4) {
        C[row * 4 + col] = sum;
    }
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < 4 && col < 4) {
        mm_tile(A, B, C, row, col);
    }
}
