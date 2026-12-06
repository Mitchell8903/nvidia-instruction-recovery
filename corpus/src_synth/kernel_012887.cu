// task: Matrices general multiplication (C=A*B^T) for float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A[input] - matrix A
//         B[input] - matrix B
//         C[output] - matrix C = A * B^T
// bounds: A is m x n, B is n x p, C is m x p
// launch: gridDim.x * blockDim.x >= m, gridDim.y * blockDim.y >= n * p

__device__ float dotProduct(float* a, float* b, int size) {
    float result = 0.0f;
    for (int i = 0; i < size; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* A, float* B, float* C, int m, int n, int p) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < m && col < p) {
        float sum = 0.0f;
        for (int k = 0; k < n; ++k) {
            sum += dotProduct(A + row * n + k, B + k * p + col, 1);
        }
        // Remove the synchronization barrier
        __syncthreads();
        C[row * p + col] = sum;
    }
}
