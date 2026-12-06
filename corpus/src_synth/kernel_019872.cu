// task: Calculate the Hessian matrix elements for vibrational analysis (double).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   A: input double array of size n*n, B: output double array of size n*n
// bounds: n > 0
// launch: grid stride loop, each thread computes one element of Hessian

extern "C" __global__ void kernel_entry(double* A, double* B, int n) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= n || col >= n) return;

    double hessian_elem = 0.0;
    for (long long i = 0; i < n; ++i) {
        for (long long j = 0; j < n; ++j) {
            if (i == row && j == col) {
                // First derivative contribution
                double diff_i = A[row * n + i] - A[(row + 1) % n * n + i];
                double diff_j = A[col * n + j] - A[col * n + (j + 1) % n];
                hessian_elem += diff_i * diff_j;
            } else if (i == row || j == col) {
                // Second derivative contribution
                double diff_i = A[row * n + i] - 2.0 * A[row * n + (i + 1) % n] + A[row * n + ((i + 2) % n)];
                double diff_j = A[col * n + j] - 2.0 * A[(col + 1) % n * n + j] + A[((col + 2) % n) * n + j];
                hessian_elem += diff_i * diff_j;
            }
        }
    }

    B[row * n + col] = hessian_elem; // WAW data race vulnerability
}
