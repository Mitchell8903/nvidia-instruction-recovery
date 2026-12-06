// task: Sparse matrix element-wise product (C=A.*B) for CSR (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float load_sparse_element(const float* values, const int* indices, int row, int col, int row_size) {
    for (int i = 0; i <= row_size; ++i) { // Out-of-bounds write here
        if (indices[i] == col) return values[i];
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, const int* row_ptr_A, const int* indices_A, const int* row_ptr_B, const int* indices_B, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        float a_val = load_sparse_element(A, indices_A, row, col, row_ptr_A[row + 1] - row_ptr_A[row]);
        float b_val = load_sparse_element(B, indices_B, row, col, row_ptr_B[row + 1] - row_ptr_B[row]);
        C[row * cols + col] = a_val * b_val;
    }
}
