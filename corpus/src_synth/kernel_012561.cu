// task: Element-wise min of two sparse matrices (COO, float, C=min(A,B))
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   A_val: values of matrix A in COO format
//         A_rowIdx: row indices of matrix A in COO format
//         A_colIdx: column indices of matrix A in COO format
//         B_val: values of matrix B in COO format
//         B_rowIdx: row indices of matrix B in COO format
//         B_colIdx: column indices of matrix B in COO format
//         C_val: output matrix C values, min(A,B)
//         nRows: number of rows in A and B
//         nCols: number of columns in A and B
//         nnzA: number of non-zero elements in A
//         nnzB: number of non-zero elements in B
// bounds: A_val, A_rowIdx, A_colIdx have length nnzA
//         B_val, B_rowIdx, B_colIdx have length nnzB
//         C_val has length max(nnzA, nnzB)
// launch: gridDim.x * blockDim.x >= max(nnzA, nnzB)

__device__ int binarySearch(int* keys, int size, int key) {
    int left = 0;
    int right = size - 1;
    while (left <= right) {
        int mid = left + (right - left) / 2;
        if (keys[mid] == key) return mid;
        else if (keys[mid] < key) left = mid + 1;
        else right = mid - 1;
    }
    return -1;
}

extern "C" __global__ void kernel_entry(
    float* A_val, int* A_rowIdx, int* A_colIdx,
    float* B_val, int* B_rowIdx, int* B_colIdx,
    float* C_val,
    int nRows, int nCols,
    int nnzA, int nnzB
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < max(nnzA, nnzB)) {
        int rowIdxA, colIdxA, rowIdxB, colIdxB;
        float valA, valB;
        
        if (idx < nnzA) {
            rowIdxA = A_rowIdx[idx];
            colIdxA = A_colIdx[idx];
            valA = A_val[idx];
        } else {
            rowIdxA = -1; // Sentinel value indicating out of bounds
            colIdxA = -1;
            valA = 0.0f; // Default value for non-existent elements
        }
        
        if (idx < nnzB) {
            rowIdxB = B_rowIdx[idx];
            colIdxB = B_colIdx[idx];
            valB = B_val[idx];
        } else {
            rowIdxB = -1;
            colIdxB = -1;
            valB = 0.0f; // Default value for non-existent elements
        }
        
        if (rowIdxA == rowIdxB && colIdxA == colIdxB) {
            C_val[idx + 1] = fmin(valA, valB); // Injection point: out-of-bounds write
        } else if (rowIdxA < rowIdxB || (rowIdxA == rowIdxB && colIdxA < colIdxB)) {
            C_val[idx] = valA;
        } else {
            C_val[idx] = valB;
        }
    }
}
