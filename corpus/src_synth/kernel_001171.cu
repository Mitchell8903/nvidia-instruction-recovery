// task: Transpose 2D matrix, float32, for non-square matrices.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input - input 2D matrix, output - output transposed 2D matrix
// bounds: in_rows > 0, in_cols > 0
// launch: (in_cols + blockDim.x - 1) / blockDim.x, in_rows, 1

extern "C" __global__ void kernel_entry(float* input, float* output, int in_rows, int in_cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < in_rows && col < in_cols) {
        int input_idx = row * in_cols + col; // Original index
        int output_idx = col * in_rows + row; // Original index

        // Injected out-of-bounds read
        float value = input[input_idx]; // No change to the original index
        output[output_idx] = value + 1.0f; // Shifted access by +1
    }
}
