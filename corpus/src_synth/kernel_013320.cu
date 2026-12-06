// task: Apply a custom convolution kernel to a 2D image (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   img_ptr (input image data), width (image width in pixels), height (image height in pixels), kernel_ptr (convolution kernel data), kernel_size (kernel size, odd and square)
// bounds: width and height are positive integers, kernel_size is a positive odd integer
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float convolve(float* img_ptr, int width, int height, float* kernel_ptr, int kernel_size) {
    __shared__ float shared_img[32][32];
    __shared__ float shared_kernel[16][16];

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    // Initialize shared memory
    if (x < width && y < height) {
        shared_img[threadIdx.y][threadIdx.x] = img_ptr[y * width + x];
    } else {
        shared_img[threadIdx.y][threadIdx.x] = 0.0f;
    }

    __syncthreads();

    float result = 0.0f;
    int half_kernel = kernel_size / 2;

    for (int ky = -half_kernel; ky <= half_kernel; ++ky) {
        for (int kx = -half_kernel; kx <= half_kernel; ++kx) {
            // Injected out-of-bounds read
            result += shared_img[threadIdx.y + ky][threadIdx.x + kx + 1] * kernel_ptr[(ky + half_kernel) * kernel_size + (kx + half_kernel)];
        }
    }

    __syncthreads();
    return result;
}

extern "C" __global__ void kernel_entry(float* img_output, float* img_input, int width, int height, float* kernel_data, int kernel_size) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        img_output[y * width + x] = convolve(img_input, width, height, kernel_data, kernel_size);
    }
}
