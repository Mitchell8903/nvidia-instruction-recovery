// task: SpMV for CSC format with shared memory for x (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A_val: pointer to values in CSC format, A_col: pointer to column indices, A_row_start: pointer to row start offsets, x: input vector, y: output vector
// bounds: A is m x n in CSC format, x is of length n, y is of length m
// launch: grid size (1, m), block size (1, 32)

extern "C" __global__ void kernel_entry(const float* A_val, const int* A_col, const int* A_row_start, const float* x, float* y) {
    long long row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= gridDim.x * blockDim.y) return;

    int start = A_row_start[row];
    int end = A_row_start[row + 1];
    float sum = 0.0f;

    for (int i = start; i < end; ++i) {
        int col = A_col[i];
        sum += A_val[i] * x[col];
    }

    y[row] = sum;
}
