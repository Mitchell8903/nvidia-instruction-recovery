// task: CEM matrix transpose (B=A^T, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, B - output matrix, M - rows in A, N - columns in A
// bounds: 0 <= i < M, 0 <= j < N
// launch: threads per block = 16x16, blocks per grid = (N+15)/16 x (M+15)/16

__device__ void transpose(float* A, float* B, int M, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        int idx_A = row * N + col;
        int idx_B = col * M + row;
        B[idx_B] = A[idx_A];  // Remove __syncthreads()
    }
}

extern "C" __global__ void kernel_entry(float* A, float* B, int M, int N) {
    transpose(A, B, M, N);
}
