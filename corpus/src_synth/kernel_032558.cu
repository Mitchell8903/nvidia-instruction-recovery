// task: Similarity search (float, Tanimoto coefficient, batched)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   A - pointer to input matrix 1, B - pointer to input matrix 2, result - pointer to output vector, nRows - number of rows, nCols - number of columns
// bounds: A and B must have dimensions nRows x nCols, result must have at least nRows elements
// launch: grid size (nRows, 1), block size (min(256, nCols), 1)

extern "C" __global__ void kernel_entry(float* A, float* B, float* result, int nRows, int nCols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nRows) return;

    int col_start = blockIdx.y * blockDim.y;
    int col_end = min(col_start + blockDim.y, nCols);

    __shared__ float shared_A[256];
    __shared__ float shared_B[256];

    int col_idx = threadIdx.x;
    if (col_idx < col_end - col_start) {
        shared_A[col_idx] = A[row * nCols + col_start + col_idx]; // Out-of-bounds read here
        shared_B[col_idx] = B[row * nCols + col_start + col_idx];
    }
    __syncthreads();

    float numerator = 0.0f;
    float denominator_A = 0.0f;
    float denominator_B = 0.0f;

    for (int col = col_start; col < col_end; ++col) {
        numerator += shared_A[col_idx] * shared_B[col];
        denominator_A += shared_A[col_idx] * shared_A[col_idx];
        denominator_B += shared_B[col_idx] * shared_B[col_idx];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        result[row] = numerator / (denominator_A + denominator_B - numerator);
    }
}
