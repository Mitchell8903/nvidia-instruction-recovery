// task: Extract diagonal of CSR matrix to a dense vector (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   csrVal - float pointer to values in CSR format
//         csrRowPtr - int pointer to row pointers in CSR format
//         csrColInd - int pointer to column indices in CSR format
//         nRows - int number of rows in the matrix
//         nCols - int number of columns in the matrix
//         diag - float pointer to store the diagonal elements
// bounds: nRows == nCols (square matrix)
// launch: gridDim.x * blockDim.x >= nRows

extern "C" __global__ void kernel_entry(float* csrVal, int* csrRowPtr, int* csrColInd, int nRows, float* diag) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (row < nRows) {
        // Find the diagonal element in this row
        for (int colIdx = csrRowPtr[row]; colIdx < csrRowPtr[row + 1]; ++colIdx) {
            if (csrColInd[colIdx] == row) {
                diag[row] = csrVal[colIdx];
                break;
            }
        }
    }
}
