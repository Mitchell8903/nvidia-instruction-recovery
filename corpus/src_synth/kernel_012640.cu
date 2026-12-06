// task: Sparse matrix-matrix multiplication (CSR x CSR, float, C=A*B, output C is CSR, with merge-based accumulation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   A_values: float* - Values of matrix A in CSR format, B_values: float* - Values of matrix B in CSR format,
//         C_values: float* - Output values for matrix C in CSR format (already allocated), A_colIndices: int* - Column indices of matrix A
//         B_colIndices: int* - Column indices of matrix B, C_colIndices: int* - Column indices of output matrix C (pre-allocated),
//         A_rowPointers: int* - Row pointers for matrix A, B_rowPointers: int* - Row pointers for matrix B,
//         C_rowPointers: int* - Row pointers for output matrix C, numARows: int - Number of rows in matrix A,
//         numBColumns: int - Number of columns in matrix B
// bounds: numARows > 0, numBColumns > 0, A_colIndices[i] < numBColumns, B_colIndices[j] < numBColumns for all i, j
// launch: numBlocks = ceil(numARows / blockDim.x), gridStride = blockDim.x

extern "C" __global__ void kernel_entry(float* A_values, float* B_values, float* C_values,
                                        int* A_colIndices, int* B_colIndices, int* C_colIndices,
                                        int* A_rowPointers, int* B_rowPointers, int* C_rowPointers,
                                        int numARows, int numBColumns) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= numARows) return;

    float sum = 0.0f;
    for (int k = A_rowPointers[row]; k < A_rowPointers[row + 1]; ++k) {
        int colA = A_colIndices[k];
        float valA = A_values[k];
        for (int l = B_rowPointers[colA]; l < B_rowPointers[colA + 1]; ++l) {
            int colB = B_colIndices[l];
            if (colB == row) {
                sum += valA * B_values[l];
            }
        }
    }

    C_values[C_rowPointers[row]] = sum;
    if (threadIdx.x < blockDim.x / 2) __syncthreads();
}
