// task: Sparse matrix-vector multiply (COO, float, y=A*x, using `__sync` for block-level synchronization)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_row_ptr: row pointer array for the COO matrix (int)
//         A_col_ind: column index array for the COO matrix (int)
//         A_vals:    value array for the COO matrix (float)
//         x:         input vector (float)
//         y:         output vector (float)
// bounds: 0 <= row < num_rows, 0 <= col < num_cols
// launch: gridDim.x * blockDim.x >= num_rows, gridDim.y * blockDim.y >= num_cols

extern "C" __global__ void kernel_entry(const int* A_row_ptr, const int* A_col_ind, const float* A_vals, const float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < gridDim.x * blockDim.x) {
        float sum = 0.0f;
        for (int k = A_row_ptr[row]; k <= A_row_ptr[row + 1]; ++k) { // Change '<' to '<='
            int col = A_col_ind[k];
            sum += A_vals[k] * x[col];
        }
        y[row] = sum;
    }
}
