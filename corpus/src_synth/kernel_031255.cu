// task: ILU(0) backward substitution (double, CSR-like traversal)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   r: input vector (double), x: output vector (double), A_val: CSR values (double), A_col: CSR column indices (int), A_row_start: CSR row starts (int), n: number of rows/columns
// bounds: A_col and A_row_start are 0-based, valid indices for r and x are [0, n-1]
// launch: grid-stride loop, block size must be at least n/256

__device__ double get_value(double* A_val, int* A_col, int idx) {
    return A_val[idx];
}

__device__ int get_column(int* A_col, int row_start, int col_idx) {
    return A_col[row_start + col_idx];
}

extern "C" __global__ void kernel_entry(double* r, double* x, double* A_val, int* A_col, int* A_row_start, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    // Initialize x[idx] to 0
    x[idx] = 0.0;

    // Forward pass for ILU(0) backward substitution
    for (int i = A_row_start[idx]; i < A_row_start[idx + 1]; ++i) {
        int col = get_column(A_col, A_row_start[idx], i);
        if (col == idx) continue; // Skip diagonal element

        double value = get_value(A_val, A_col, i);
        x[col] -= value * x[idx]; // Out-of-bounds write: x[col + 1]
    }

    // Ensure all writes are visible
    __syncthreads();
}
