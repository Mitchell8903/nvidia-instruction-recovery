// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with pre-computed partition for x)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* A_val,   // Sparse matrix values in CSR format
    const int* A_col_ind,// Column indices for each row
    const int* A_row_ptr, // Row pointers for CSR format
    const float* x,       // Input vector x
    float* y,           // Output vector y
    int N,              // Number of rows in matrix A and length of vectors x and y
    int nnz             // Number of non-zero elements in matrix A
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float sum = 0.0f;
    for (int j = A_row_ptr[idx]; j < A_row_ptr[idx + 1]; ++j) {
        int col = A_col_ind[j];
        sum += A_val[j] * x[col];
    }
    y[idx + 1] = sum; // Out-of-bounds write
}
