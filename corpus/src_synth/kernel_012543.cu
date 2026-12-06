// task: Sparse matrix-vector multiply (CSR, float, y=A*x, for non-square matrices)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A_val (float*): non-zero elements of the sparse matrix, A_rowPtr (int*): row pointers for the sparse matrix, A_colInd (int*): column indices for the sparse matrix, x (const float*): input vector, y (float*): output vector
// bounds: A has m rows and n columns, A_val size is nnz (non-zero elements), A_rowPtr size is m+1, A_colInd size is nnz, x length is n, y length is m
// launch: gridDim.x * blockDim.x >= nnz

__device__ float dot_product(const float* x, const int* indices, int start, int end) {
    float result = 0.0f;
    for (int i = start; i < end; ++i) {
        result += x[indices[i]];
    }
    return result;
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_rowPtr, const int* A_colInd, const float* x, float* y, int m, int n, int nnz) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nnz) {
        int row = A_rowPtr[idx];
        int col = A_colInd[idx] + 1; // Out-of-bounds read here
        atomicAdd(&y[row], A_val[idx] * x[col]);
    }
}
