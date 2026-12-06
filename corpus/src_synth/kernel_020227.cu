// task: Perform matrix-vector multiplication for DFT orbital update (double, blocked)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   M - rows in A and B, N - columns in A and elements in v, A - input matrix, v - input vector, C - output vector
// bounds: M > 0, N > 0, C must be pre-allocated with at least M elements
// launch: 1D grid with block size N

__device__ double dotProduct(const double* a, const double* b, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(double* A, const double* v, double* C, int M, int N) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M) {
        double result = 0.0;
        for (int i = 0; i < N; ++i) {
            result += A[row * N + i] * v[i];
        }
        // Missing __syncthreads() here
        C[row] = result;
    }
}
