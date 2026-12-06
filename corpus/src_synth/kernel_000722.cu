// task: Sparse matrix row sum reduction to dense vector (CSR, float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   inputValues: pointer to float values in CSR format
//         inputRowPtrs: pointer to int row pointers in CSR format
//         numRows: number of rows in the matrix
//         numCols: number of columns in the matrix
//         output: pointer to float array where results will be stored
// bounds: numRows > 0, numCols > 0
// launch: <numRows> blocks, each with 1 thread per block
extern "C" __global__ void kernel_entry(const float* inputValues, const int* inputRowPtrs, int numRows, int numCols, float* output) {
    int row = blockIdx.x;
    if (row >= numRows) return;

    float sum = 0.0f;
    for (int colIndex = inputRowPtrs[row]; colIndex < inputRowPtrs[row + 1]; ++colIndex) {
        sum += inputValues[colIndex];
    }

    int tid = threadIdx.x;
    if (tid == 0) { __syncthreads(); } // Divergent barrier

    output[row] = sum;
}
