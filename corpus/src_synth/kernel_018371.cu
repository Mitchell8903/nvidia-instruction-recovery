// task: Direct Conv with padding='valid', 3x3 kernel, half
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: float* - input data of size (H_in x W_in)
//         output: float* - output data of size (H_out x W_out)
//         kernel: float* - 3x3 kernel
// bounds: H_in and W_in are positive integers, H_out and W_out are derived from H_in and W_in
// launch: grid-stride loop with H_out and W_out blocks

extern "C" __global__ void kernel_entry(const float* input, float* output, const float* kernel) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row >= gridDim.y * blockDim.y || col >= gridDim.x * blockDim.x) return;

    const int H_in = gridDim.y * blockDim.y;
    const int W_in = gridDim.x * blockDim.x;
    const int kernel_size = 3;

    float sum = 0.0f;

    for (int i = -1; i <= 1; ++i) {
        for (int j = -1; j <= 1; ++j) {
            int in_row = row + i;
            int in_col = col + j;

            if (in_row >= 0 && in_row < H_in && in_col >= 0 && in_col < W_in) {
                sum += input[in_row * W_in + in_col] * kernel[(i + 1) * kernel_size + (j + 1)];
            }
        }
    }

    output[row * gridDim.x * blockDim.x + col] = sum;
}
