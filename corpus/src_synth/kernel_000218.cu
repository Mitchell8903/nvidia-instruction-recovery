// task: Matrix row-wise mean (vector B[i]=mean(A[i,:])) float
// injection_type: safe

#include <cuda_runtime.h>

// args:   A (input matrix), B (output vector), rows (number of rows in A), cols (number of columns in A)
// bounds: A is at least rows x cols, B has at least rows elements
// launch: rows blocks, 1 thread per block

__device__ float mean(float* row, int length) {
    float sum = 0.0f;
    for (int i = 0; i < length; ++i) {
        sum += row[i];
    }
    return sum / length;
}

extern "C" __global__ void kernel_entry(float* A, float* B, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;

    float* row_start = &A[row * cols];
    B[row] = mean(row_start, cols);
}
