// task: Direct Conv, 7x7 kernel, stride 2, float
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input: input image data, width: input image width, height: input image height, output: output feature map, kw: kernel width, kh: kernel height, stride: stride
// bounds: input width and height must be multiples of stride
// launch: gridDim.x * blockDim.x >= (width - kw + 1) / stride, gridDim.y * blockDim.y >= (height - kh + 1) / stride

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int kw, int kh, int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= (width - kw + 1) / stride || idy >= (height - kh + 1) / stride) return;

    long long out_idx = idy * (width - kw + 1) / stride + idx;
    output[out_idx] = 0.0f;

    for (int ky = 0; ky < kh; ++ky) {
        for (int kx = 0; kx < kw; ++kx) {
            long long in_idx = ((idy * stride + ky) * width + idx * stride + kx);
            if (in_idx >= 0 && in_idx < width * height) {
                output[out_idx] += input[in_idx]; // Out-of-bounds read here
            }
        }
    }

    __syncthreads();
}
