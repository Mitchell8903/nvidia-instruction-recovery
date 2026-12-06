// task: Calculate the spectral norm of an operator matrix (double, SVD of matrix)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - input matrix, m x n, double pointer to device memory
// bounds: m > 0, n > 0, m <= n
// launch: grid-stride loop over rows of A

__device__ double norm(double* row, int n) {
    double sum = 0.0;
    for (int i = 0; i < n; ++i) { // Original line
        sum += row[i] * row[i]; // Original line
    }
    return sqrt(sum);
}

extern "C" __global__ void kernel_entry(double* A, int m, int n, double* result) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < m) { // Original line
        double* row = A + idx * n; // Original line
        result[idx] = norm(row, n); // Original line
    }
}
