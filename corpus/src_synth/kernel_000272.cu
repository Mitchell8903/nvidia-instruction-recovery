// task: Matrix-matrix multiply (C=A*B) float, A column-major, B column-major
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A: input matrix A in column-major order, size m x k
//         B: input matrix B in column-major order, size k x n
//         C: output matrix C in column-major order, size m x n
// bounds: 0 <= i < m, 0 <= j < n, 0 <= k < k
// launch: gridDim.x * blockDim.x >= m and gridDim.y * blockDim.y >= n

extern "C" __global__ void kernel_entry(const float* A, const float* B, float* C,
                                      int m, int n, int k) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row >= m || col >= n) return;

    float sum = 0.0f;
    for (int i = 0; i < k; ++i) {
        sum += A[row + i * m] * B[i + col * k];
    }
    C[row + col * m] = sum; // Removed __syncthreads() here
}
