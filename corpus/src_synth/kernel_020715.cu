// task: 2D Convolution (direct method) with float inputs
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src_data - input image data as a 2D array of floats
//         src_width - width of the input image in pixels
//         src_height - height of the input image in pixels
//         kernel_data - convolution kernel data as a 2D array of floats
//         kernel_width - width of the convolution kernel in pixels
//         kernel_height - height of the convolution kernel in pixels
//         dst_data - output image data as a 2D array of floats
// bounds: src_data must be at least src_height x src_width, kernel_data must be at least kernel_height x kernel_width, dst_data must be at least (src_height - kernel_height + 1) x (src_width - kernel_width + 1)
// launch: gridDim.x = ceil(src_width / blockDim.x), gridDim.y = ceil(src_height / blockDim.y), blockDim.x > 0, blockDim.y > 0

extern "C" __global__ void kernel_entry(float* src_data, int src_width, int src_height, float* kernel_data, int kernel_width, int kernel_height, float* dst_data) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= src_width - kernel_width + 1 || y >= src_height - kernel_height + 1) return;

    float sum = 0.0f;

    for (int ky = 0; ky < kernel_height; ++ky) {
        for (int kx = 0; kx < kernel_width; ++kx) {
            const int src_x = x + kx;
            const int src_y = y + ky;
            sum += src_data[src_y * src_width + src_x] * kernel_data[ky * kernel_width + kx];
        }
    }

    if (threadIdx.x % 2 == 0) __syncthreads(); // Introduce divergence at the barrier

    dst_data[y * (src_width - kernel_width + 1) + x] = sum;
}
