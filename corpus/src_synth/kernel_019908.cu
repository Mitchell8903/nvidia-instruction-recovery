// task: Householder transformation for matrix reduction (double precision).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   M - input matrix, d - diagonal elements, h - Householder vectors, n - size of the matrix
// bounds: M is a double precision square matrix of size n x n, d and h are arrays of doubles of size n
// launch: one block per row of the matrix
extern "C" __global__ void kernel_entry(double* M, double* d, double* h, int n) {
    int row = blockIdx.x;
    if (row >= n) return;

    // Compute Householder vector for current row
    double sum = 0.0;
    for (int j = row + 1; j <= n; ++j) { // Injected out-of-bounds read here
        sum += M[row * n + j] * M[row * n + j];
    }
    h[row * n + row] = -M[row * n + row] > sum ? M[row * n + row] : -sum;
    d[row] = 2.0 / (h[row * n + row] * h[row * n + row]);
    h[row * n + row] += sum;

    // Apply Householder transformation to the current row and all rows below
    for (int j = row + 1; j < n; ++j) {
        double alpha = 0.0;
        for (int k = row + 1; k < n; ++k) {
            alpha += M[row * n + k] * h[j * n + k];
        }
        alpha *= d[row];

        for (int k = row + 1; k < n; ++k) {
            M[row * n + k] -= alpha * h[j * n + k];
        }
    }
}
