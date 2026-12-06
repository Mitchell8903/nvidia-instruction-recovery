// task: Perform Gaussian blur on a 2D crystal structure image (float, texture memory, 9x9 kernel)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_image: float pointer to the input image data
//         output_image: float pointer to the output image data
//         width: width of the image in pixels
//         height: height of the image in pixels
// bounds: width and height must be positive integers
// launch: grid-stride loop with block size 16x16

extern "C" __global__ void kernel_entry(float* input_image, float* output_image, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    __shared__ float shared_kernel[9];
    int kernel_index = 0;
    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx, ++kernel_index) {
            shared_kernel[kernel_index] = exp(-(kx * kx + ky * ky) / 2.0f);
        }
    }

    __syncthreads();

    float sum = 0.0f;
    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx, ++kernel_index) {
            int sx = x + kx;
            int sy = y + ky;
            if (sx >= width || sy >= height) continue;
            sum += input_image[sy * width + sx] * shared_kernel[kernel_index]; // OOB read
        }
    }

    output_image[y * width + x] = sum / 9.0f;
}
