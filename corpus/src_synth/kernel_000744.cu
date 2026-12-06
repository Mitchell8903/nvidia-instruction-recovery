// task: CSR SpMV for specific block sizes (e.g., 2x2, 4x4) using explicit unrolling (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* csr_val, 
    const int* csr_row_ptr, 
    const int* csr_col_ind, 
    float* y, 
    const float* x, 
    int N) {
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= N) return;

    float sum = 0.0f;
    for (int k = csr_row_ptr[row]; k < csr_row_ptr[row + 1]; ++k) {
        int col = csr_col_ind[k];
        sum += csr_val[k] * x[col];
    }
    y[row] = sum;
}
