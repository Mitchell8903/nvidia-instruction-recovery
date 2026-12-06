// task: Element-wise multiply with broadcast (matrix * column vector), float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_matrix: pointer to float matrix of size rows x cols
// bounds: rows > 0, cols > 0
// launch: gridDim.x * blockDim.x >= rows, gridDim.y * blockDim.y == cols

extern "C" __global__ void kernel_entry(float* output_matrix, const float* input_matrix, const float* column_vector, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < rows && col < cols) {
        float sum = 0.0f;
        for (int i = 0; i < cols; ++i) {
            sum += input_matrix[row * cols + i] * column_vector[i];
        }
        output_matrix[row * cols + col] = sum;
    }
}
