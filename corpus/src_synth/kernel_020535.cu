// task: Compute inverse of a small symmetric matrix block using Cholesky decomposition, shared memory, double.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(double* A, int n) {
    // args:   A - pointer to the matrix, n - size of the matrix
    // bounds: 0 <= i < n, 0 <= j < n
    // launch: gridDim.x * blockDim.x >= n

    __shared__ double S[16]; // Shared memory for storing the lower triangular matrix

    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= n) return;

    // Copy A to shared memory
    S[threadIdx.x] = A[idx * n + threadIdx.x];

    // Perform Cholesky decomposition
    for (int k = 0; k <= threadIdx.x; ++k) {
        double sum = 0.0;
        if (k > 0) {
            for (int j = 0; j < k; ++j) {
                sum += S[j] * S[j];
            }
        }
        S[k] -= sum;
    }

    // Compute the inverse of the lower triangular matrix
    double inv_diagonal = 1.0 / S[threadIdx.x]; // Removed __syncthreads() here
    for (int k = threadIdx.x + 1; k < n; ++k) {
        double sum = 0.0;
        if (threadIdx.x >= k) continue;
        for (int j = 0; j <= threadIdx.x; ++j) {
            sum += S[j] * A[idx * n + idx + k - j];
        }
        S[k] -= sum * inv_diagonal;
    }

    // Copy the result back to global memory
    A[idx * n + threadIdx.x] = (threadIdx.x == idx) ? inv_diagonal : 0.0;
}
