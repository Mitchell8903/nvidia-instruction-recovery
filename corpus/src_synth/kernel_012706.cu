// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with `__brkpt` for debugging)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float dot_product(const float* x, const int* col_idx, const float* val, int start, int end) {
    float result = 0.0f;
    for (int i = start; i <= end; ++i) { // Change '<' to '<='
        result += x[col_idx[i]] * val[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* y, const float* A_val, const int* A_col_idx, const int* A_row_ptr, const float* x, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < rows) {
        int start = A_row_ptr[row];
        int end = A_row_ptr[row + 1];
        
        y[row] = dot_product(x, A_col_idx, A_val, start, end);
    }
}
