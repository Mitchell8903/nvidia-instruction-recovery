// task: SpMV for Packed Coordinate Format (PCFO) using stream compaction (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val: pointer to float values in CSR format, A_row_ptr: pointer to row pointers in CSR format, A_col_ind: pointer to column indices in CSR format, x: input vector of floats, y: output vector of floats
// bounds: matrix dimensions must be positive integers, vectors must have appropriate lengths
// launch: grid size = (num_rows + block_size - 1) / block_size, block size is a power of 2

__device__ float get_value(int* row_ptr, int* col_ind, float* val, int row, int col) {
    for (int i = row_ptr[row]; i < row_ptr[row + 1]; ++i) {
        if (col_ind[i] == col) {
            return val[i];
        }
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* A_val, int* A_row_ptr, int* A_col_ind, float* x, float* y, int num_rows, int num_cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row >= num_rows) return;

    y[row] = 0.0f;
    for (int col = 0; col < num_cols; ++col) {
        y[row] += get_value(A_row_ptr, A_col_ind, A_val, row, col) * x[col];
    }
}
