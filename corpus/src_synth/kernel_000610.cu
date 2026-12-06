// task: BSR SpMM for double (C=A*B), A sparse (BSR), B dense, C dense
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void bsrSpMM(long long i, const double* A_val, const int* A_row_ptr, const int* A_col_ind, const double* B, double* C) {
    const int row_size = A_row_ptr[i + 1] - A_row_ptr[i];
    for (int j = 0; j < row_size; ++j) {
        const long long A_val_offset = i * row_size + j;
        const double a_value = A_val[A_val_offset];

        const int block_col = j / 9;
        const int block_row = j % 9;

        for (int k = 0; k < 9; ++k) {
            const long long b_offset = A_col_ind[A_val_offset] * 81 + block_col * 9 + k;
            const double b_value = B[b_offset];

            const int c_offset = i * k + block_row * 9 + k; // Out-of-bounds read here
            C[c_offset] += a_value * b_value;
        }
    }
}

extern "C" __global__ void kernel_entry(const double* A_val, const int* A_row_ptr, const int* A_col_ind, const double* B, double* C) {
    const long long row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= gridDim.y * blockDim.y) return;

    bsrSpMM(row, A_val, A_row_ptr, A_col_ind, B, C);
}
