// task: Compute log-determinant of a symmetric positive definite matrix (from Cholesky factor, double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A - input symmetric positive definite matrix in Cholesky form (double), n - size of matrix
// bounds: n > 0
// launch: grid-stride loop over rows, each thread computes log-determinant

extern "C" __global__ void kernel_entry(double* A, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i >= n) return;

    double sum_log_diag = 0.0;
    for (int j = 0; j <= i; ++j) {
        sum_log_diag += log(A[i * n + j]);
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Divergent barrier
    A[n * n + i] = sum_log_diag;
}
