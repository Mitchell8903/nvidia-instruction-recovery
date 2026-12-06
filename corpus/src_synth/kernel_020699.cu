// task: Matrix multiplication (C=A*B) with shared memory tiling
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - input matrix a, B - input matrix b, C - output matrix c, M - number of rows in A, N - number of columns in B and C, K - number of columns in A and rows in B
// bounds: M > 0, N > 0, K > 0
// launch: gridDim.x * blockDim.x >= M, gridDim.y * blockDim.y >= N

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int M, int N, int K) {
    // Shared memory for tiling
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    // Calculate the row and column indices of the output element
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Accumulator for the result
    float Cval = 0.0f;

    // Loop over the tiles
    for (int k = 0; k < K; k += 16) {
        // Load data into shared memory if within bounds
        int a_row = row;
        int a_col = k + threadIdx.x;
        int b_row = k + threadIdx.y;
        int b_col = col;

        As[threadIdx.y][threadIdx.x] = (a_row < M && a_col < K) ? A[a_row * K + a_col] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (b_row < K && b_col < N) ? B[b_row * N + b_col] : 0.0f;

        __syncthreads();

        // Perform the matrix multiplication for the current tile
        for (int m = 0; m < 16; ++m) {
            Cval += As[threadIdx.y][m] * Bs[m][threadIdx.x];
        }

        __syncthreads();
    }

    // Write the result to global memory if within bounds
    if (row < M && col < N) {
        C[row * N + col] = Cval;
    }
}
