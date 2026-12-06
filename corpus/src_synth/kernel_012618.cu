// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with `__threadfence_block` for shared memory)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_vals: values of non-zero elements in CSR format
//         A_row_ptr: row pointers of CSR format
//         A_col_ind: column indices of CSR format
//         x: input vector, size is equal to the number of columns in A
//         y: output vector, size is equal to the number of rows in A
// bounds: A_vals, A_row_ptr, and A_col_ind must be valid pointers
// launch: gridDim.x * blockDim.x should be at least the number of rows in A

extern "C" __global__ void kernel_entry(float* A_vals, int* A_row_ptr, int* A_col_ind, float* x, float* y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= A_row_ptr[gridDim.x * blockDim.x]) return;

    __shared__ float s_y;
    s_y = 0.0f;
    // Removed __syncthreads()

    for (int col = A_row_ptr[row]; col < A_row_ptr[row + 1]; ++col) {
        int col_idx = A_col_ind[col];
        s_y += A_vals[col] * x[col_idx];
    }
    // Removed __syncthreads()

    y[row] = s_y;
}
