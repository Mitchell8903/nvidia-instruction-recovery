// task: Sparse matrix element-wise division (C=A./B) for COO (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   C - output matrix (float*), A - input matrix (float*), B - divisor matrix (float*), nnz - number of non-zero elements (int)
// bounds: A, B must be valid for all indices [0, nnz-1]; C must have at least nnz elements
// launch: 1D block and grid size arbitrary; kernel should handle varying nnz without out-of-bounds access

extern "C" __global__ void kernel_entry(float* C, const float* A, const float* B, int nnz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= nnz) {  // Change from < to <= to introduce out-of-bounds write
        C[idx] = A[idx] / B[idx];
    }
}
