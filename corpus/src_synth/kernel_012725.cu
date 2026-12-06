// task: Convert CSR to DENSE (float, fill zeros)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   csrValues: float* - pointer to the values array of the CSR matrix
//         csrColIndices: int* - pointer to the column indices array of the CSR matrix
//         csrRowPointers: int* - pointer to the row pointers array of the CSR matrix
//         denseMatrix: float* - pointer to the dense matrix where the result will be stored
//         numRows: int - number of rows in the CSR matrix
//         numCols: int - number of columns in the CSR matrix
// bounds: csrColIndices and csrRowPointers are valid for all i in [0, csrValues.length]
// launch: gridDim.x * blockDim.x = numRows, gridDim.y * blockDim.y = numCols
extern "C" __global__ void kernel_entry(float* csrValues, int* csrColIndices, int* csrRowPointers, float* denseMatrix, int numRows, int numCols) {
    const long long row = blockIdx.x * blockDim.x + threadIdx.x;
    const long long col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < numRows && col < numCols) {
        for (int i = csrRowPointers[row]; i < csrRowPointers[row + 1]; ++i) {
            if (csrColIndices[i] == col) {
                denseMatrix[row * numCols + col] = csrValues[i];
                break;
            }
        }
        // Injected non-atomic write instead of atomicAdd/Exch/CAS
        denseMatrix[row * numCols + col] = csrValues[0]; // Use a fixed index or variable that can cause race
        __syncthreads();
        if (denseMatrix[row * numCols + col] == 0.0f) {
            denseMatrix[row * numCols + col] = 0.0f; // Ensure zero for uninitialized entries
        }
    }
}
