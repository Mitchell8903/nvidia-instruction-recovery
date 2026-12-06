// task: Compute coefficients of polynomial basis functions (double) for LSM using QR decomposition (small matrix).
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - double pointer to input matrix, m - number of rows, n - number of columns, C - double pointer to output matrix
// bounds: m > 0, n > 0, A points to a valid memory location with m*n elements, C points to a valid memory location with m*n elements
// launch: grid stride loop, each thread processes one element of the output matrix

extern "C" __global__ void kernel_entry(double* A, int m, int n, double* C) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * n) return;

    int row = idx / n;
    int col = idx % n;
    double sum = 0.0;
    for (int j = 0; j < n; ++j) {
        sum += A[row * n + j] * A[col * n + j];
    }
    C[idx] = sum;

    __syncthreads();
}
