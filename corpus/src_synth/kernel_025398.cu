// task: Compute 2D Convolution (im2col + GEMM) (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   in_data - input image data (H x W)
//         kernel - convolutional kernel data (K x K x C)
//         out_data - output feature map data (out_H x out_W x C)
//         H, W - dimensions of the input image
//         K - size of the convolution kernel
//         S - stride of the convolution
// bounds: in_data is at least (H + 2*K - S) x (W + 2*K - S) x C
// launch: gridDim.x = ceil(out_W / blockDim.x), gridDim.y = ceil(out_H / blockDim.y)
extern "C" __global__ void kernel_entry(float* __restrict__ in_data, float* __restrict__ kernel, float* __restrict__ out_data, int H, int W, int C, int K, int S) {
    const int out_W = (W + 2*K - S) / S;
    const int out_H = (H + 2*K - S) / S;

    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < out_H && col < out_W) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            for (int l = 0; l < K; ++l) {
                int in_row = row * S + k;
                int in_col = col * S + l;
                for (int c = 0; c < C; ++c) {
                    sum += kernel[k*K+C*l+c] * in_data[(in_row*W + in_col)*C + c];
                }
            }
        }
        out_data[row*out_W*C + col*C + 1] = sum; // Out-of-bounds write
    }
}
