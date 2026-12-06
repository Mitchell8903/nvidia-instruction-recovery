// task: CSR SpMV with register blocking for small dense blocks within rows (float)
// injection_type: divergent_thread

// args:   A_val: float* - pointer to values in the CSR matrix, A_row_ptr: int* - pointer to row pointers, A_col_idx: int* - pointer to column indices, x: float* - input vector, y: float* - output vector, num_rows: int - number of rows in the matrix
// bounds: none
// launch: grid stride loop

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* A_val, int* A_row_ptr, int* A_col_idx, float* x, float* y, int num_rows) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (row >= num_rows) return;

    float acc = 0.0f;

    int start = A_row_ptr[row];
    int end = A_row_ptr[row + 1];

    for (int i = start; i < end; ++i) {
        acc += A_val[i] * x[A_col_idx[i]];
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Injected barrier divergence

    y[row] = acc;
}
