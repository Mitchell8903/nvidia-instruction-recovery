// task: CSR SpMM for float (C=A*B), A sparse, B dense, C dense, using __fma_rn
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* A_val, const int* A_row_ptr, const int* A_col_ind,
    const float* B, float* C,
    int M, int K, int N) {
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= M || col >= N) return;

    float c_value = 0.0f;
    for (int k = A_row_ptr[row]; k < A_row_ptr[row + 1]; ++k) {
        int col_A = A_col_ind[k];
        if (col_A == col) {
            c_value += __fma_rn(A_val[k], B[col * K + col_A], c_value);
        }
    }

    C[row * N + col] = c_value;  // Race condition here
}
