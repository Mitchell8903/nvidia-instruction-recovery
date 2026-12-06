// task: Search `int` array for first element in a sparse matrix row (CSR format)
// injection_type: safe

#include <cuda_runtime.h>

// args:   rowPtr: Pointer to CSR row pointer array, colInd: Pointer to CSR column index array, val: Pointer to CSR value array, numRows: Number of rows in the matrix, numCols: Number of columns in the matrix, targetRow: The row to search for the first non-zero element
// bounds: rowPtr must be of size numRows+1, colInd and val must be of size rowPtr[numRows], 0 <= targetRow < numRows
// launch: One block per row, one thread per element in the row

extern "C" __global__ void kernel_entry(const int* rowPtr, const int* colInd, float* val, int numRows, int numCols, int targetRow) {
    const int rowStart = rowPtr[targetRow];
    const int rowEnd = rowPtr[targetRow + 1];

    if (rowStart < rowEnd) {
        for (int idx = rowStart; idx < rowEnd; ++idx) {
            if (colInd[idx] != -1) { // Assuming -1 is used for padding or zero value
                val[idx] = 1.0f; // Marking the first non-zero element
                __syncthreads();
                break;
            }
        }
    }
}
