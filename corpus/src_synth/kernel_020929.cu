// task: Matrix permutation by index array (row permutation)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   mat     - input matrix of size rows x cols
//         idx     - permutation index array of size rows
//         output  - output matrix of size rows x cols
// bounds: rows and cols must be positive integers
// launch: gridDim.x * blockDim.x >= rows

__device__ float get_value(float* mat, int rows, int cols, int row, int col) {
    return mat[row * cols + col];
}

__device__ void set_value(float* mat, int rows, int cols, int row, int col, float value) {
    mat[row * cols + col] = value;
}

extern "C" __global__ void kernel_entry(float* mat, int* idx, float* output, int rows, int cols) {
    long long row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= rows) return;

    for (int col = 0; col < cols; ++col) {
        int permuted_row = idx[row];
        float value = get_value(mat, rows, cols, permuted_row, col);
        set_value(output, rows, cols, row, col + 1, value); // Out-of-bounds write here
    }
}
