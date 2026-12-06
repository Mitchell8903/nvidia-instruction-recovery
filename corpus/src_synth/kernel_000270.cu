// task: Matrix-matrix multiply (C=A*B) float, A row-major, B column-major
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A - pointer to input matrix A in row-major order (MxK)
//         B - pointer to input matrix B in column-major order (KxN)
//         C - pointer to output matrix C in row-major order (MxN)
// bounds: M, N, K >= 1
// launch: gridDim.x * blockDim.x = M and gridDim.y * blockDim.y = N

__device__ float matrix_multiply(float a, float b) {
    return a * b;
}

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += matrix_multiply(A[row * K + k], B[k * N + col]);
        }
        C[row * N + col] = sum;  // Removed atomicAdd and if guard
    }
}
