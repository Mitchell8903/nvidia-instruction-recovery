// task: CEM 2D image convolution with a kernel (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to input image data (in), size: width and height of the input, kernel: pointer to convolution kernel data (k), ksize: width and height of the kernel, output: pointer to output image data (out)
// bounds: 0 <= x < size.width, 0 <= y < size.height
// launch: gridDim.x = (size.width + 15) / 16, blockDim.x = 16, gridDim.y = (size.height + 15) / 16, blockDim.y = 16

__device__ float convolve(const float* in, int x, int y, const float* k, int kx, int ky, int w, int h) {
    float sum = 0.0f;
    for (int i = -ky; i <= ky; ++i) {
        for (int j = -kx; j <= kx; ++j) {
            int nx = x + j;
            int ny = y + i;
            if (nx >= 0 && nx < w && ny >= 0 && ny < h) {
                sum += in[ny * w + nx] * k[(ky + i) * kx + (kx + j)];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(const float* input, const float* kernel, int width, int height, int kwidth, int kheight, float* output) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        if (threadIdx.x % 2 == 0) { __syncthreads(); }
        output[y * width + x] = convolve(input, x, y, kernel, kwidth / 2, kheight / 2, width, height);
    }
}
