// task: Batched matrix-matrix multiply (C_b=A_b*B_b) float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_b - input matrix A in global memory, B_b - input matrix B in global memory, C_b - output matrix C in global memory
// bounds: A_b and B_b are square matrices of size N x N, C_b is also an N x N matrix. N is assumed to be a multiple of the block size.
// launch: Grid dimension (N/blockSize.x, N/blockSize.y), Block dimension (blockSize.x, blockSize.y)

extern "C" __global__ void kernel_entry(const float* A_b, const float* B_b, float* C_b, int N) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= N || col >= N) return;

    float sum = 0.0f;

    for (int k = 0; k <= N; k += 16) { // Out-of-bounds read: change '<' to '<='
        As[threadIdx.y][threadIdx.x] = A_b[row * N + k + threadIdx.x];
        Bs[threadIdx.y][threadIdx.x] = B_b[(k + threadIdx.y) * N + col];

        __syncthreads();

        for (int m = 0; m < 16; ++m) {
            sum += As[threadIdx.y][m] * Bs[m][threadIdx.x];
        }

        __syncthreads();
    }

    C_b[row * N + col] = sum;
}
