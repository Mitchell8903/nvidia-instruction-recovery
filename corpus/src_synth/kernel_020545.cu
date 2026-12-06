// task: Copy elements from a symmetric matrix stored in lower triangular form to full matrix, double.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A - input symmetric matrix in lower triangular form (double*), n - size of the matrix (int)
// bounds: A is a valid pointer to an allocated array of size n*n, n >= 1
// launch: grid stride loop with one block per row

__device__ double load_with_bounds_check(double* A, int idx, int n) {
    if (idx >= 0 && idx < n * n) {
        return A[idx];
    } else {
        return 0.0; // or some appropriate default value
    }
}

extern "C" __global__ void kernel_entry(double* A, int n) {
    const int row = blockIdx.x;
    const int col = threadIdx.x;

    if (col >= row) {
        double val = load_with_bounds_check(A, row * n + col, n);
        A[row * n + col] = val; // removed __syncthreads()
        __syncthreads(); // moved here
        A[col * n + row] = val;
    }
}
