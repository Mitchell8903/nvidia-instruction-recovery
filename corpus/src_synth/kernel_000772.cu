// task: SpMM, where A is sparse (CSR), B is sparse (CSR), C is dense, with row-per-block approach for A (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_row_ptr: pointer to row offsets of sparse matrix A (int)
//         A_col_ind: pointer to column indices of sparse matrix A (int)
//         A_val:     pointer to non-zero values of sparse matrix A (float)
//         B_row_ptr: pointer to row offsets of sparse matrix B (int)
//         B_col_ind: pointer to column indices of sparse matrix B (int)
//         B_val:     pointer to non-zero values of sparse matrix B (float)
//         C:         dense matrix C (float)
// bounds: A and B must have compatible dimensions for multiplication
// launch: gridDim.x * blockDim.x should be greater than or equal to the number of rows in A

extern "C" __global__ void kernel_entry(const int* A_row_ptr, const int* A_col_ind, const float* A_val,
                                          const int* B_row_ptr, const int* B_col_ind, const float* B_val,
                                          float* C) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= A_row_ptr[gridDim.x * blockDim.x]) return;

    float sum = 0.0f;
    for (int ai = A_row_ptr[row]; ai < A_row_ptr[row + 1]; ++ai) {
        int col_a = A_col_ind[ai];
        float val_a = A_val[ai];

        for (int bi = B_row_ptr[col_a]; bi < B_row_ptr[col_a + 1]; ++bi) {
            int col_b = B_col_ind[bi];
            float val_b = B_val[bi];

            if (col_b == row) {
                sum += val_a * val_b;
                break; // only one non-zero element per column in B
            }
        }
    }

    C[row] = sum;
}
