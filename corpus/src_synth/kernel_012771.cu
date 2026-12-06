// task: Sparse matrix in-place clip row indices (CSR, int, to min/max range)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   data - input/output array of integers representing non-zero elements of a sparse matrix
//         rowPtr - input array of integers representing the start index of each row in the CSR format
//         colInd - input array of integers representing the column indices corresponding to non-zero elements
//         numRows - number of rows in the sparse matrix
//         numCols - number of columns in the sparse matrix
//         minIdx - minimum allowable index value
//         maxIdx - maximum allowable index value
// bounds: numRows > 0, numCols > 0, data and rowPtr have length at least max(rowPtr), colInd has length at least max(data)
// launch: blockSize must be a power of 2, gridDim.x * blockDim.x >= max(rowPtr)

extern "C" __global__ void kernel_entry(int* data, int* rowPtr, int* colInd, int numRows, int numCols, int minIdx, int maxIdx) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < numRows) {
        int start = rowPtr[row];
        int end = rowPtr[row + 1];
        for (int i = start; i <= end; ++i) { // Change '<' to '<='
            colInd[i] = max(minIdx, min(maxIdx, colInd[i]));
        }
    }
}
