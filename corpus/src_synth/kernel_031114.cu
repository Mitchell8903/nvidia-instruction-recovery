// task: Compute 2D convolution with small kernel, single precision, shared memory for kernel
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: input image data (float), width: input image width (int), height: input image height (int), kernel_data: convolution kernel data (float), kernel_width: kernel width (int), kernel_height: kernel height (int)
// bounds: width > 0, height > 0, kernel_width > 0, kernel_height > 0
// launch: grid stride loop, explicit bounds checks, shared memory for kernel

__device__ float convolve(float* input_data, int width, int height, const float* kernel_data, int kernel_width, int kernel_height) {
    __shared__ float shared_kernel[16][16];
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Load kernel into shared memory
    if (threadIdx.x < kernel_width && threadIdx.y < kernel_height) {
        shared_kernel[threadIdx.y][threadIdx.x] = kernel_data[threadIdx.y * kernel_width + threadIdx.x];
    }
    __syncthreads();

    float result = 0.0f;
    for (int ky = -kernel_height / 2; ky <= kernel_height / 2; ++ky) {
        for (int kx = -kernel_width / 2; kx <= kernel_width / 2; ++kx) {
            int ix = x + kx;
            int iy = y + ky;

            if (ix >= 0 && ix < width && iy >= 0 && iy < height) {
                result += input_data[iy * width + ix] * shared_kernel[ky + kernel_height / 2][kx + kernel_width / 2];
            }
        }
    }

    return result;
}

extern "C" __global__ void kernel_entry(float* output, float* input_data, int width, int height, const float* kernel_data, int kernel_width, int kernel_height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        output[y * width + x] = convolve(input_data, width, height, kernel_data, kernel_width, kernel_height);
    }
}
