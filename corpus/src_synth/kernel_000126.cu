// task: Matrix transpose out-of-place (B=A^T) float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A - input matrix, B - output matrix, N - number of rows, M - number of columns
// bounds: A[N][M], B[M][N]
// launch: gridDim.x = (N + blockDim.x - 1) / blockDim.x, gridDim.y = (M + blockDim.y - 1) / blockDim.y, blockDim.x and blockDim.y are powers of two

extern "C" __global__ void kernel_entry(float* A, float* B, int N, int M) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < M) {
        B[col * N + row] = A[row * M + col]; // Removed __syncthreads()
    }
}
