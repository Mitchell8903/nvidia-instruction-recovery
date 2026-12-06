// task: Calculate stress tensor for a single FEM element (double, B-matrix multiplication)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   B - double matrix, A - double vector, C - output double vector
// bounds: B is m x n, A is n x 1, C is m x 1
// launch: (m + blockDim.x - 1) / blockDim.x blocks, 1 thread per block

__device__ void matmul(double* B, int m, int n, double* A, double* C, int idx) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < m) {
        double sum = 0.0;
        for (int j = 0; j < n; ++j) {
            sum += B[i * n + j] * A[j];
        }
        __syncthreads(); // Missing synchronization barrier
        C[idx] = sum;
    }
}

extern "C" __global__ void kernel_entry(double* B, int m, int n, double* A, double* C) {
    matmul(B, m, n, A, C, blockIdx.x);
}
