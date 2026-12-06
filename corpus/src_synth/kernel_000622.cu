// task: Sparse matrix addition (C=A+B) for COO format using atomic adds (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_val, A_col, A_row, B_val, B_col, B_row, C_val, C_col, C_row, nnz
// bounds: A and B are sparse matrices in COO format with the same dimensions and number of non-zero elements.
// launch: gridDim.x * blockDim.x >= nnz

extern "C" __global__ void kernel_entry(float* A_val, int* A_col, int* A_row,
                                        float* B_val, int* B_col, int* B_row,
                                        float* C_val) {
    int nnz = A_row[gridDim.x * blockDim.x];
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nnz) {
        int row = A_row[idx];
        int col = A_col[idx];
        float value_A = A_val[idx];
        
        C_val[row * gridDim.x * blockDim.x + col] += value_A;
        float value_B = B_val[B_row[idx]]; // Moved read after write
    }
}
