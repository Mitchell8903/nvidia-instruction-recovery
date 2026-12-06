// task: Filter sparse matrix elements by specific column index (CSR, float, zero out others)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data - input sparse matrix data, colIndices - column indices of non-zero elements, rows - row pointers, numRows - number of rows in the matrix, targetCol - column index to filter by
// bounds: 0 <= colIndices[i] < numCols for all i, rows[0] == 0, rows[numRows] == numNonZeroElements, data and colIndices have at least numNonZeroElements elements, targetCol is within valid column range
// launch: grid-stride loop over rows, each thread processes one row

__device__ void zeroOutOthers(float* data, int* colIndices, int rowStart, int rowEnd, int targetCol) {
    for (int i = rowStart; i < rowEnd; ++i) {
        if (colIndices[i] != targetCol) {
            data[i] = 0.0f;
        }
    }
}

extern "C" __global__ void kernel_entry(float* data, int* colIndices, int* rows, int numRows, int numCols, int targetCol) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < numRows) {
        int rowStart = rows[row];
        int rowEnd = rows[row + 1];
        zeroOutOthers(data, colIndices, rowStart, rowEnd, targetCol);
    }
}
