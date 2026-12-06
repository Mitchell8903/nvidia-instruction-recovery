// task: 2D Convolution (direct, NCHW, K spatial 7x7, stride 1, pad 3) for float
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float convolve(float *input, float *kernel, int x, int y, int c, int height, int width, int channels) {
    float sum = 0.0f;
    for (int ky = 0; ky < 7; ++ky) {
        for (int kx = 0; kx < 7; ++kx) {
            int ix = x + kx - 3;
            int iy = y + ky - 3;
            if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                sum += input[(iy * width + ix) * channels + c] * kernel[ky * 7 + kx];
            }
        }
    }
    return sum;
}

extern "C" __global__ void kernel_entry(float *input, float *output, float *kernel, int height, int width, int channels) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int c = blockIdx.z;

    if (x >= width || y >= height || c >= channels) return;

    output[(y * width + x) * channels + c] = convolve(input, kernel, x, y, c, height, width, channels);
}
