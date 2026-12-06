// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with conditional output writing)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_colIdx, const int* A_rowPtr, const float* x, float* y, bool* valid_idx, int n) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < n) {
        float sum = 0.0f;
        for (int j = A_rowPtr[row]; j < A_rowPtr[row + 1]; ++j) {
            sum += A_val[j] * x[A_colIdx[j]];
        }
        
        y[row + 1] = sum; // Out-of-bounds write: y[row + 1] instead of y[row]
        valid_idx[row] = true;
    }
}
