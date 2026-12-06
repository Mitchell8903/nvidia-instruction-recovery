// task: Zero-pad 2D float input for FFT to next power of 2
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in - input array, 2D float, row-major order
//         out - output array, 2D float, zero-padded, row-major order
//         rows_in - number of rows in the input array
//         cols_in - number of columns in the input array
// bounds: rows_in and cols_in are positive integers
// launch: grid stride loop, blocks should match or exceed rows_in

__device__ float clamp(float value) {
    return value < 0.0f ? 0.0f : (value > 1.0f ? 1.0f : value);
}

extern "C" __global__ void kernel_entry(float* in, float* out, int rows_in, int cols_in) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Calculate the padded indices
    int row_padded = min(row, rows_in - 1);
    int col_padded = min(col, cols_in - 1);

    // Zero-pad output array
    out[row * cols_in + col] = 0.0f;

    // Copy input to output if within bounds
    if (row <= rows_in && col <= cols_in) { // oob_read vulnerability here
        out[row * cols_in + col] = in[row * cols_in + col];
    }

    __syncthreads();
}
