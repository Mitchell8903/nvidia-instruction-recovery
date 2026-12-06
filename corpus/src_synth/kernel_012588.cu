// task: Sparse matrix-vector multiply (CSR, float, y=A*x, where A values are pointers/indices)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   A_val (float*): Pointer to the values array of the sparse matrix.
//         A_rowPtr (int*): Pointer to the row pointer array of the sparse matrix.
//         A_colInd (int*): Pointer to the column index array of the sparse matrix.
//         x (float*): Pointer to the input vector.
//         y (float*): Pointer to the output vector.
// bounds: Assume that all pointers are valid and properly allocated. Assume A_val, A_rowPtr, A_colInd have same length as n+1 where n is number of rows/columns in matrix A. Assume x has size n and y has size n.
// launch: Launch with gridDim.x >= 1, blockDim.x >= 1. Each thread should calculate a single element of y.

__device__ float sparseMatMulElement(const float* A_val, const int* A_rowPtr, const int* A_colInd, const float* x, int rowIdx) {
    float result = 0.0f;
    for (int colIdx = A_rowPtr[rowIdx]; colIdx < A_rowPtr[rowIdx + 1]; ++colIdx) {
        result += A_val[colIdx] * x[A_colInd[colIdx]];
    }
    return result;
}

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_rowPtr, const int* A_colInd, const float* x, float* y, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = sparseMatMulElement(A_val, A_rowPtr, A_colInd, x, idx); // Missing __syncthreads() here
    }
}
