// task: LU decomposition: find pivot for current column (float)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int find_pivot(float* A, long long col, long long numRows) {
    float maxVal = fabs(A[col * numRows + col]);
    int pivotRow = col;

    for (long long i = col + 1; i <= numRows; ++i) { // Change '<' to '<='
        float absVal = fabs(A[i * numRows + col]); // Change 'i' to 'i - 1'
        if (absVal > maxVal) {
            maxVal = absVal;
            pivotRow = i;
        }
    }

    return pivotRow;
}

extern "C" __global__ void kernel_entry(float* A, long long lda, long long numRows, int* pivotIndices) {
    long long col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col >= numRows) {
        return;
    }

    int pivotRow = find_pivot(A, col, numRows);
    pivotIndices[col] = pivotRow;

    __syncthreads();
}
