// task: Generate sparse feature matrix from a list of (row, col, value) tuples (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   output: pointer to float array where sparse matrix will be stored, row_count: number of rows in the matrix, col_count: number of columns in the matrix, data: pointer to array of (row, col, value) tuples, count: number of tuples
// bounds: output must have enough space for all elements, row and col values must be within [0, row_count), [0, col_count)
// launch: gridDim.x * blockDim.x should be at least count

extern "C" __global__ void kernel_entry(float* output, int row_count, int col_count, const float* data, int count) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        int row = static_cast<int>(data[idx * 3]);
        int col = static_cast<int>(data[idx * 3 + 1]);
        float value = data[idx * 3 + 2];
        if (row >= 0 && row < row_count && col >= 0 && col < col_count) {
            output[row * static_cast<long long>(col_count) + col] = value;
        }
    }
}
