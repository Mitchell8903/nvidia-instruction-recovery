// task: Sparse matrix-vector multiply (CSR, float, y=A*x, where x is a small vector cached in registers)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_val: values of sparse matrix A, A_col: column indices, A_row: row pointers, x: input vector, y: output vector
// bounds: A_row[nrows] is valid, A_col[A_row[i]:A_row[i+1]] and A_val[A_row[i]:A_row[i+1]] are valid for i < nrows, 0 <= x[j] for j = 0..ncols-1, y has space for nrow elements
// launch: Launch with at least one block per row, threads in a block can be any number but should fit in shared memory

extern "C" __global__ void kernel_entry(float* A_val, int* A_col, int* A_row, float* x, float* y) {
    const int nrow = A_row[gridDim.x];
    const int row = blockIdx.x;
    if (row >= nrow) return;

    float sum = 0.0f;
    for (int k = A_row[row]; k < A_row[row + 1]; ++k) {
        int col = A_col[k];
        if (threadIdx.x % 2 == 0) { // Injected barrier divergence
            __syncthreads();
        }
        sum += A_val[k] * x[col];
    }

    y[row] = sum;
}
