// task: Sparse matrix-vector multiplication (SPMV, CSR format) (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   matVal: float* - pointer to the non-zero values of the sparse matrix
//         matColIdx: int* - pointer to the column indices corresponding to matVal
//         matRowPtr: int* - pointer to the row pointers (CSR format)
//         vecX: float* - pointer to the input vector
//         vecY: float* - pointer to the output vector
// bounds: N = matrix rows, M = matrix non-zero elements, maxBlockRows <= 1024
// launch: block size of at least (maxBlockRows, 1), grid size of at least ((N + maxBlockRows - 1) / maxBlockRows, 1)
extern "C" __global__ void kernel_entry(const float* matVal, const int* matColIdx, const int* matRowPtr, const float* vecX, float* vecY) {
    long long row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= gridDim.x * blockDim.y) return;

    float sum = 0.0f;
    for (int j = matRowPtr[row]; j < matRowPtr[row + 1]; ++j) {
        int col = matColIdx[j];
        if (col == row) continue; // Skip diagonal elements to avoid self-multiplication
        sum += matVal[j] * vecX[col];
    }
    __syncthreads();

    vecY[row] = sum; // Removed the guard, causing a WAW race
}
