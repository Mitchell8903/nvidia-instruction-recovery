// task: Sparse matrix-vector multiply (CSR, float, y=A*x, with error handling for out-of-bounds access)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_val: Pointer to values of the CSR matrix in global memory.
//         A_rowPtr: Pointer to row pointers of the CSR matrix in global memory.
//         A_colInd: Pointer to column indices of the CSR matrix in global memory.
//         x_vec: Input vector x in global memory.
//         y_vec: Output vector y in global memory.
// bounds: A_val, A_rowPtr, and A_colInd must be valid for their respective dimensions.
// launch: Each thread should handle a single element of y.

extern "C" __global__ void kernel_entry(float* A_val, int* A_rowPtr, int* A_colInd, float* x_vec, float* y_vec) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= blockDim.x * gridDim.x) return;

    float y_val = 0.0f;
    for (int i = A_rowPtr[idx]; i < A_rowPtr[idx + 1]; ++i) {
        int j = A_colInd[i];
        if (j >= 0 && j < blockDim.x * gridDim.x) {
            y_val += A_val[i] * x_vec[j];
        }
    }
    y_vec[idx] = y_val;
}
