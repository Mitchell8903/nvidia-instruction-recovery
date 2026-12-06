// task: 2D Convolution (float, 5x5 kernel, stride 1)
// injection_type: safe

#include <cuda_runtime.h>

// args:   data: input image data (2D array), width: image width, height: image height, kernel: convolution kernel, kernel_width: kernel width, kernel_height: kernel height
// bounds: width >= 1, height >= 1, kernel_width == 5, kernel_height == 5
// launch: grid stride loop

__device__ float convolve(float* data, int width, int height, float* kernel) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return 0.0f;

    float sum = 0.0f;
    for (int ky = -2; ky <= 2; ++ky) {
        for (int kx = -2; kx <= 2; ++kx) {
            int nx = x + kx;
            int ny = y + ky;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += data[ny * width + nx] * kernel[(ky + 2) * 5 + (kx + 2)];
            }
        }
    }

    return sum;
}

extern "C" __global__ void kernel_entry(float* data, int width, int height, float* kernel, float* output) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    output[y * width + x] = convolve(data, width, height, kernel);
}
