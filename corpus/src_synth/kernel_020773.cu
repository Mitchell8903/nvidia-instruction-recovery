// task: Pad a 2D tensor with zeros (symmetric padding)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: The input tensor to pad, of size [rows, cols]
//         output: The output tensor to store the padded result, of size [rows + 2*pad_rows, cols + 2*pad_cols]
//         rows: Number of rows in the input tensor
//         cols: Number of columns in the input tensor
//         pad_rows: Number of rows to pad on each side of the input tensor
//         pad_cols: Number of columns to pad on each side of the input tensor
// bounds: rows, cols, pad_rows, pad_cols must be non-negative integers
// launch: The grid and block dimensions should be chosen such that each thread processes a single element of the output tensor

extern "C" __global__ void kernel_entry(char* __restrict__ input, char* __restrict__ output, int rows, int cols, int pad_rows, int pad_cols) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < rows + 2 * pad_rows && col < cols + 2 * pad_cols) {
        int output_row = row - pad_rows;
        int output_col = col - pad_cols;

        if (output_row >= 0 && output_row < rows && output_col >= 0 && output_col < cols) {
            output[row * (cols + 2 * pad_cols) + col] = input[output_row * cols + output_col];
        } else {
            output[row * (cols + 2 * pad_cols) + col] = 0;
        }
    }
}
