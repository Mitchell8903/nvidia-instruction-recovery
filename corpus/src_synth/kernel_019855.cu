// task: Orthogonalize basis set using Gram-Schmidt (double precision).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A - basis vectors [n, d] double precision, B - orthonormalized basis vectors [n, d] double precision
// bounds: n > 0, d > 0
// launch: (n/d+1)*d threads

__device__ void gram_schmidt_step(double* a, double* b, int idx, int n, int d) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    double dot_product = 0.0;
    for (int j = 0; j < d; ++j) {
        dot_product += a[i * d + j] * b[idx * d + j];
    }

    for (int j = 0; j < d; ++j) {
        a[i * d + j] -= dot_product * b[idx * d + j]; // Out-of-bounds write here
    }
}

extern "C" __global__ void kernel_entry(double* A, double* B, int n, int d) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    for (int j = 0; j < d; ++j) {
        B[i * d + j] = (i == j) ? 1.0 : 0.0;
    }

    __syncthreads();

    for (int k = 0; k < i; ++k) {
        gram_schmidt_step(A, B, i, n, d);
    }

    __syncthreads();
}
