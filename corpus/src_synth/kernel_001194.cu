// task: Pad a 2D tensor to a specific output size, float32.
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: pointer to input tensor, output: pointer to output tensor, in_rows: number of rows in input tensor, in_cols: number of columns in input tensor, out_rows: desired number of rows in output tensor, out_cols: desired number of columns in output tensor
// bounds: in_rows >= 0, in_cols >= 0, out_rows > 0, out_cols > 0, output tensor has enough space to hold the padded tensor
// launch: grid-stride loop over rows and columns
extern "C" __global__ void kernel_entry(float* input, float* output, int in_rows, int in_cols, int out_rows, int out_cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < out_rows && col < out_cols) {
        if (row < in_rows && col < in_cols) {
            output[row * out_cols + col] = input[row * in_cols + col];
        } else {
            output[row * out_cols + col] = 0.0f; // Pad with zero
        }
    }
}
