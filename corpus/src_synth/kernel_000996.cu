// task: Pad 2D tensor with replication padding, float32.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   input: input 2D tensor, output: output 2D tensor, pad_top: top padding, pad_bottom: bottom padding, pad_left: left padding, pad_right: right padding
// bounds: input tensor must be at least (pad_top + pad_bottom + height) x (pad_left + pad_right + width)
// launch: grid size = ((height + pad_top + pad_bottom + block_dim.y - 1) / block_dim.y, (width + pad_left + pad_right + block_dim.x - 1) / block_dim.x), block size = block_dim

extern "C" __global__ void kernel_entry(float* input, float* output, int height, int width, int pad_top, int pad_bottom, int pad_left, int pad_right) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= height + pad_top + pad_bottom || col >= width + pad_left + pad_right) return;

    int in_row = row - pad_top;
    int in_col = col - pad_left;

    // Injected vulnerability: non-atomic write instead of atomicAdd
    output[row * (width + pad_left + pad_right) + col] += input[in_row * width + in_col];
}
