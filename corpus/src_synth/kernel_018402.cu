// task: Max pooling with explicit zero padding, 2x2 kernel, float
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input: input image, width: input width, height: input height, pad_width: padding width, pad_height: padding height, output: output buffer
// bounds: width and height must be multiples of 2 for this kernel
// launch: gridDim.x = (width + 3) / 4, gridDim.y = (height + 3) / 4, blockDim.x = 4, blockDim.y = 4

__device__ float maxPooling(float a, float b) {
    return fmaxf(a, b);
}

extern "C" __global__ void kernel_entry(const float* input, int width, int height, int pad_width, int pad_height, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= pad_width || x < width - pad_width || y >= pad_height || y < height - pad_height) {
        return;
    }

    float max_val = -__FLT_MAX__;
    for (int ky = 0; ky < 2; ++ky) {
        for (int kx = 0; kx < 2; ++kx) {
            int input_idx = ((y + ky) * width + x + kx) * 4;
            max_val = maxPooling(max_val, input[input_idx]);
        }
    }

    // Removed __syncthreads()
    // int output_idx = ((y - pad_height) * (width - 2 * pad_width) + x - pad_width) * 4;
    // output[output_idx] = max_val;

    // Swapped the order of read and write
    int output_idx = ((y - pad_height) * (width - 2 * pad_width) + x - pad_width) * 4;
    output[output_idx] = max_val; // This line is now out of sync with the previous read
}
