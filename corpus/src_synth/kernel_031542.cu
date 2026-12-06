// task: Sparse triangular solve (forward, CSR, cdouble, level-set parallelism)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A - pointer to the CSR matrix values, x - pointer to the input vector, y - pointer to the output vector, n - number of rows/columns in the matrix
// bounds: A is a valid CSR matrix with dimensions n x n. x and y are arrays of length n.
// launch: <n> threads per block, blocks per grid dynamically determined

__device__ double compute_dot_product(double* a, double* b, int size) {
    double sum = 0.0;
    for (int i = 0; i < size; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const double* A_vals, const int* A_row_ptr, const int* A_col_ind, const double* x, double* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    // Initialize y[idx] to 0
    y[idx] = 0.0;

    // Compute the dot product of A[idx,:] and x
    for (int i = A_row_ptr[idx]; i < A_row_ptr[idx + 1]; ++i) {
        int col = A_col_ind[i];
        if (col <= idx) continue; // Only consider upper triangular part
        y[idx] -= A_vals[i] * x[col];
    }

    __syncthreads();
}
