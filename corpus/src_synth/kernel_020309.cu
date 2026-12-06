// task: Perform an iterative update for solving self-consistent field equations (double, matrix-vector ops)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A: input matrix, x: input vector, y: output vector, n: size of the vectors/matrices
// bounds: A is an n x n matrix, x and y are length n vectors
// launch: grid size (1), block size (n)

__device__ double dotProduct(const double* A, const double* x, long long i, long long j, int n) {
    double sum = 0.0;
    for (long long k = 0; k < n; ++k) {
        sum += A[i * n + k] * x[k];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const double* A, const double* x, double* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) {
        return;
    }

    y[idx] = dotProduct(A, x, idx, 0, n); // Out-of-bounds write here
}
