// task: Matrix transpose out-of-place (B=A^T) half
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, B - output matrix, M - rows of A, N - cols of A
// bounds: 0 <= row < M, 0 <= col < N
// launch: (M + blockDim.y - 1) / blockDim.y, N / blockDim.x

extern "C" __global__ void kernel_entry(float* A, float* B, int M, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        int idx_A = row * N + col;
        int idx_B = col * M + row;
        B[idx_B] = A[idx_A];  // Removed __syncthreads() here
    }
}
