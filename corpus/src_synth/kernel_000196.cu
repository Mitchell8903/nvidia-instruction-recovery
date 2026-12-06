// task: Triangular matrix-matrix multiply (C=A*B) float, B is upper triangular
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input matrix (float), B - input matrix (float), C - output matrix (float)
// bounds: A and B are square matrices of size N x N, C is also a N x N matrix
// launch: gridDim.x = blockDim.x = gridDim.y = blockDim.y = ceil(N / 32.0f)

__device__ float dot_product(float* A, float* B, int N) {
    float sum = 0.0f;
    for (int i = 0; i < N; ++i) {
        sum += A[i] * B[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k <= col; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum; // Remove __syncthreads()
    }
}
