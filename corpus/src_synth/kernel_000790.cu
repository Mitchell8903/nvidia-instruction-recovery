// task: CSR SpMV for float, where the x vector is streamed from host memory using unified memory hints
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   A_csr_val: Pointer to the values array of the CSR matrix
//         A_csr_row_ptr: Pointer to the row pointer array of the CSR matrix
//         A_csr_col_ind: Pointer to the column index array of the CSR matrix
//         x: Pointer to the input vector x in unified memory
//         y: Pointer to the output vector y on device
// bounds: A_csr_val, A_csr_row_ptr, and A_csr_col_ind have valid indices for the given size of the matrix
// launch: Grid stride loop, block size should be 128
extern "C" __global__ void kernel_entry(const float* A_csr_val, const int* A_csr_row_ptr, const int* A_csr_col_ind, const float* x, float* y) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < gridDim.x * blockDim.x) {
        float sum = 0.0f;
        for (int j = A_csr_row_ptr[row]; j < A_csr_row_ptr[row + 1]; ++j) {
            sum += A_csr_val[j] * x[A_csr_col_ind[j]];
        }
        y[row] = sum;  // Removed __syncthreads() here
    }
}
