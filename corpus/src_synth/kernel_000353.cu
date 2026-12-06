// task: Matrix column average reduction (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input_matrix: pointer to input matrix, rows: number of rows, cols: number of columns
// bounds: rows > 0, cols > 0
// launch: grid stride loop
extern "C" __global__ void kernel_entry(float* input_matrix, int rows, int cols, float* output) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col >= cols) return;

    float sum = 0.0f;
    for (int row = 0; row < rows; ++row) {
        if (threadIdx.x % 2 == 0) { // Introduce divergence
            sum += input_matrix[row * cols + col];
        }
    }

    output[col] = sum / rows;
}
