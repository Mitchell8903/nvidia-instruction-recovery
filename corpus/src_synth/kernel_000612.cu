// task: BSR SpMM for int8 (C=A*B), A sparse (BSR), B dense (int8), C dense (int32), quantized
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void computeElement(int32_t* C, const int8_t* A_val, const int8_t* B, 
                               int row_idx, int col_idx, int block_row_size, 
                               int block_col_size, int bsr_row_ptr) {
    int32_t sum = 0;
    for (int k = 0; k <= block_col_size; ++k) { // Change '<' to '<='
        int8_t a_val = A_val[(row_idx / block_row_size) * block_row_size * block_col_size + 
                             row_idx % block_row_size * block_col_size + k];
        int8_t b_val = B[(col_idx * block_col_size) + k];
        sum += static_cast<int32_t>(a_val) * static_cast<int32_t>(b_val);
    }
    C[row_idx * block_col_size + col_idx] = sum;
}

extern "C" __global__ void kernel_entry(int32_t* C, const int8_t* A_val, const int8_t* B, 
                                       int nnzb, int rows, int cols, int block_row_size, 
                                       int block_col_size, int bsr_row_ptr) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols) {
        computeElement(C, A_val, B, row, col, block_row_size, 
                       block_col_size, bsr_row_ptr);
    }
}
