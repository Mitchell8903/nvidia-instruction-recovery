// task: Im2col based convolution, 3x3 kernel, float
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input: pointer to input image, stride: image width, output: pointer to output feature map, padding: amount of padding on each side
// bounds: input is at least (H + 2*padding) x (W + 2*padding) pixels, output is H x W
// launch: gridDim.x = (W - kernel_size + 1) / blockDim.x + 1, gridDim.y = (H - kernel_size + 1) / blockDim.y + 1

extern "C" __global__ void kernel_entry(float* input, int stride, float* output, int padding) {
    const int H = blockDim.y * gridDim.y;
    const int W = blockDim.x * gridDim.x;
    const int C = 1; // assuming grayscale images for simplicity
    const int kernel_size = 3;

    const int h_idx = blockIdx.y * blockDim.y + threadIdx.y;
    const int w_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (h_idx < H && w_idx < W) {
        __shared__ float shared_input[kernel_size][kernel_size];
        int in_idx = (h_idx + padding) * stride + (w_idx + padding);
        for (int i = 0; i < kernel_size; ++i) {
            for (int j = 0; j < kernel_size; ++j) {
                int shared_h = h_idx + i - padding;
                int shared_w = w_idx + j - padding;
                if (shared_h >= 0 && shared_h < H + 2 * padding && shared_w >= 0 && shared_w < W + 2 * padding) {
                    shared_input[i][j] = input[in_idx + shared_w];
                } else {
                    shared_input[i][j] = 0.0f; // zero-padding
                }
            }
        }

        __syncthreads();

        float sum = 0.0f;
        for (int i = 0; i < kernel_size; ++i) {
            for (int j = 0; j < kernel_size; ++j) {
                sum += shared_input[i][j];
            }
        }

        int out_idx = h_idx * W + w_idx;
        output[out_idx] = sum; // out-of-bounds write here
    }
}
