// task: Orthogonalize MO coefficients C using canonical orthogonalization (C' = S^(-1/2) C), double.
// injection_type: safe

#include <cuda_runtime.h>

// args:   C - input matrix, C' - output matrix, S - diagonal matrix of singular values
// bounds: C and C' must be at least n x n matrices, S is an array of length n with non-negative elements
// launch: gridDim.x * blockDim.x >= n

extern "C" __global__ void kernel_entry(double* C, double* C_prime, double* S, int n) {
    long long i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * n) {
        long long row = i / n;
        long long col = i % n;
        double sum = 0.0;
        for (int k = 0; k < n; ++k) {
            sum += C[row * n + k] * sqrt(S[k]);
        }
        C_prime[i] = sum;
    }
}
