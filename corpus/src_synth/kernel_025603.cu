// task: Transpose a matrix (half)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float get_element(const float* mat, int rows, int cols, int row, int col) {
    return mat[row * cols + col];
}

__device__ void set_element(float* mat, int rows, int cols, int row, int col, float value) {
    mat[row * cols + col] = value; // Removed atomic operation
}

extern "C" __global__ void kernel_entry(float* input, float* output, int rows, int cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows && col < cols / 2) {
        set_element(output, cols, rows, col, row, get_element(input, rows, cols, row, col));
        set_element(output, cols, rows, row, col + cols / 2, get_element(input, rows, cols, row, col + cols / 2));
    }
}
