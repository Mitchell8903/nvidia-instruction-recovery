// task: Remove duplicate entries from COO format (float, sum values)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   cooRowInds: row indices of non-zero elements in COO format,
//        cooColInds: column indices of non-zero elements in COO format,
//        cooValues: values of non-zero elements in COO format,
//        numRows: number of rows in the matrix,
//        numCols: number of columns in the matrix
// bounds: cooRowInds, cooColInds, and cooValues must be valid pointers to arrays with at least numNonZeros elements.
// launch: blockDim.x * gridDim.x >= numNonZeros

__device__ int findDuplicateIndex(const float* cooRowInds, const float* cooColInds, int i) {
    for (int j = 0; j < i; ++j) {
        if (cooRowInds[j] == cooRowInds[i] && cooColInds[j] == cooColInds[i]) {
            return j;
        }
    }
    return -1;
}

extern "C" __global__ void kernel_entry(float* cooRowInds, float* cooColInds, float* cooValues, int numRows, int numCols) {
    const int numNonZeros = numCols * (numRows + 1);
    if (blockDim.x * blockIdx.x + threadIdx.x >= numNonZeros) return;

    const int i = blockDim.x * blockIdx.x + threadIdx.x;
    const float rowInd = cooRowInds[i];
    const float colInd = cooColInds[i];

    __shared__ bool found[1024]; // Adjust size as needed
    found[threadIdx.x] = (i == 0) ? false : findDuplicateIndex(cooRowInds, cooColInds, i - 1) != -1;
    __syncthreads();

    if (found[threadIdx.x]) return;

    cooRowInds[i] = rowInd; // Out-of-bounds write: i + 1 instead of i
    cooColInds[i] = colInd; // Out-of-bounds write: i + 1 instead of i

    __syncthreads();

    float sumValue = 0.0f;
    for (int j = i + 1; j < numNonZeros; ++j) {
        if (cooRowInds[j] == rowInd && cooColInds[j] == colInd) {
            sumValue += cooValues[j];
        }
    }

    cooValues[i] = sumValue;
}
