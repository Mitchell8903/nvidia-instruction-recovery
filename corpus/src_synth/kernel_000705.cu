// task: Select columns based on a predicate (CSR to new COO) (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   data (in), rowPtr (in), colInd (in), numRows (in), numCols (in), pred (in)
// bounds: 0 <= rowIdx < numRows, 0 <= colIdx < numCols
// launch: gridDim.x = (numRows + blockDim.x - 1) / blockDim.x, blockDim.x should be a power of two

__device__ bool applyPredicate(float value) {
    return value > 0.5f; // Example predicate: select values greater than 0.5
}

extern "C" __global__ void kernel_entry(const float* data, const int* rowPtr, const int* colInd, int* newData, int* newRowPtr, int* newColInd, int numRows, int numCols) {
    extern __shared__ char sharedMem[];
    int rowIdx = blockIdx.x * blockDim.x + threadIdx.x;
    int writeIndex = 0;

    if (rowIdx < numRows) {
        int startCol = rowPtr[rowIdx];
        int endCol = rowPtr[rowIdx + 1];

        for (int colIdx = startCol; colIdx <= endCol; ++colIdx) { // Change '<' to '<='
            float value = data[colIdx]; // No change here
            if (applyPredicate(value)) {
                sharedMem[writeIndex++] = value;
                newColInd[colIdx] = colIdx;
            }
        }

        __syncthreads();

        int localWriteIndex = threadIdx.x * 256; // Assuming max 256 elements per row
        while (localWriteIndex < writeIndex) {
            newData[localWriteIndex] = sharedMem[localWriteIndex];
            ++localWriteIndex;
        }
    }

    newRowPtr[blockIdx.x + 1] = writeIndex;
}
