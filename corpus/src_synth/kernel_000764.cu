// task: CSR SpMV for single column matrix (dense vector) product (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_val - values of the sparse matrix in CSR format, float*
//         A_col - column indices of the sparse matrix in CSR format, int*
//         A_row_start - row start indices of the sparse matrix in CSR format, int*
//         x - dense vector for multiplication, float*
//         y - result vector after multiplication, float*
// bounds: A_val, A_col, A_row_start have dimensions MxN
// launch: Grid size is (M+255)/256, block size is 256

extern "C" __global__ void kernel_entry(float* A_val, int* A_col, int* A_row_start, float* x, float* y) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= gridDim.x * blockDim.x) return;

    long long sum = 0.0f;
    for (int j = A_row_start[row]; j <= A_row_start[row + 1]; ++j) { // out-of-bounds read
        sum += A_val[j] * x[A_col[j]];
    }
    y[row] = sum;
}
