// task: Transform Skip Mode for 4x4 block (residual check, int16)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input data, output: output data, stride: width of the block
// bounds: input and output must be at least 4x4 blocks, stride >= 4
// launch: gridDim.x * blockDim.x = number of rows, gridDim.y * blockDim.y = number of columns

extern "C" __global__ void kernel_entry(short* __restrict__ input, short* __restrict__ output, int stride) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= 4 || col >= 4) return;

    short sum = 0;
    for (int i = 0; i < 4; ++i) {
        sum += input[row * stride + col];
    }
    output[row * stride + col] = sum;
}
