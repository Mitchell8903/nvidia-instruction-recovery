// task: Matrix-Vector multiplication with sparse weight matrix (CSR format) for float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   w_data: float* - Pointer to the non-zero values of the sparse matrix.
//         w_row_ptr: int* - Pointer to the row pointers (CSR format).
//         w_col_ind: int* - Pointer to the column indices (CSR format).
//         x: float* - Input vector.
//         y: float* - Output vector.
// bounds: gridDim.x * blockDim.x must be greater than or equal to the number of rows in the matrix.
// launch: Launch with at least one block and one thread per row.
extern "C" __global__ void kernel_entry(float* w_data, int* w_row_ptr, int* w_col_ind, float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < gridDim.x * blockDim.x) {
        float sum = 0.0f;
        for (int k = w_row_ptr[row]; k < w_row_ptr[row + 1]; ++k) {
            int col = w_col_ind[k];
            sum += w_data[k] * x[col];
        }
        y[row] = sum; // Non-atomic write instead of atomicAdd
    }
}
