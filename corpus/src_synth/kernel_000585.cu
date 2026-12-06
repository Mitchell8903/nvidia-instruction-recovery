// task: BSR SpMV for float (y=A*x)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_col: column indices of matrix A
//         A_val: non-zero values of matrix A
//         A_row_ptr: row pointers of matrix A
//         x: input vector x
//         y: output vector y
// bounds: A_col, A_val, and A_row_ptr are valid for the given number of non-zero elements
// launch: grid size should be at least (num_rows + block_size - 1) / block_size

extern "C" __global__ void kernel_entry(int* A_col, float* A_val, int* A_row_ptr, float* x, float* y, int num_rows) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;

    float acc = 0.0f;
    for (int i = A_row_ptr[row]; i < A_row_ptr[row + 1]; ++i) {
        int col = A_col[i];
        float val = A_val[i];
        acc += val * x[col];
    }
    y[row] = acc;
}
