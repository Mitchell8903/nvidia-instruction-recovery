// task: Find last non-zero element per row (CSR, int, output column index)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   csrVal - values of the sparse matrix in CSR format
//         csrRowPtr - row pointers of the sparse matrix in CSR format
//         numRows - number of rows in the matrix
//         numCols - number of columns in the matrix
//         outputColIdx - output array to store column indices of last non-zero elements
// bounds: csrVal, csrRowPtr are valid arrays; 0 <= csrRowPtr[i] < csrRowPtr[i+1]; 0 <= i < numRows
// launch: gridDim.x = (numRows + blockDim.x - 1) / blockDim.x; blockSize.x = blockDim.x

extern "C" __global__ void kernel_entry(const int* csrVal, const int* csrRowPtr, int numRows, int numCols, int* outputColIdx) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= numRows) return;

    int lastNonZeroCol = -1;
    for (int col = csrRowPtr[row]; col < csrRowPtr[row + 1]; ++col) {
        if (csrVal[col] != 0) {
            lastNonZeroCol = col % numCols; // Assuming columns are zero-based
        }
    }

    if (threadIdx.x == 0) { __syncthreads(); } // Introduce barrier divergence

    outputColIdx[row] = lastNonZeroCol;
}
