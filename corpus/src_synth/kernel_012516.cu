// task: Convert CSR to CSC format (float, using sorting network for indices)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(const float* csr_vals, const int* csr_rowPtrs, const int* csr_colInds,
                                       float* csc_vals, int* csc_colPtrs, int* csc_rowInds, int numRows, int numCols) {
    __shared__ int rowStart, rowEnd;
    __shared__ int colIdx;

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (threadIdx.y == 0) {
        rowStart = csr_rowPtrs[row];
        rowEnd = csr_rowPtrs[row + 1];
        colIdx = -1;
    }
    __syncthreads();

    for (int i = rowStart; i < rowEnd; ++i) {
        int destCol = csr_colInds[i];
        float val = csr_vals[i];

        // Sorting network to find the correct position for the value
        if (destCol < col) {
            csc_rowInds[row * numCols + colIdx] = destCol;
            csc_vals[row * numCols + colIdx] = val;
            colIdx--;
        }
    }

    __syncthreads();

    if (threadIdx.y == 0) {
        csc_colPtrs[col + 1] = rowEnd - rowStart;
    }
}
