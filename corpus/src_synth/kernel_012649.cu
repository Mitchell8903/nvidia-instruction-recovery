// task: Element-wise round sparse matrix values (CSR, float, to nearest integer)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_val - input csr matrix values, A_row_ptr - row pointers, A_col_ind - column indices, n_rows - number of rows, n_cols - number of columns
// bounds: n_rows and n_cols must be positive integers, A_val size is equal to the sum of the elements in A_row_ptr
// launch: grid stride loop with each thread processing a single element

__device__ float round_to_nearest(float val) {
    return floor(val + 0.5f);
}

extern "C" __global__ void kernel_entry(float* A_val, const int* A_row_ptr, const int* A_col_ind, int n_rows, int n_cols) {
    long long row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n_rows) return;

    for (long long col = A_row_ptr[row]; col < A_row_ptr[row + 1]; ++col) {
        if (threadIdx.x < 32) { __syncthreads(); } // Injected barrier divergence
        A_val[col] = round_to_nearest(A_val[col]);
    }
}
