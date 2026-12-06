// task: Apply a 3x3 Sobel filter to detect edges in a 2D cloud image (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   input_image: input 2D cloud image, output_image: output edge-detected image
// bounds: width, height are positive integers
// launch: gridDim.x and blockDim.x must be multiples of 3

__device__ float sobel_x(float* img, int x, int y, int width) {
    return -img[(y - 1) * width + (x - 1)] - 2 * img[y * width + (x - 1)] - img[(y + 1) * width + (x - 1)]
           + img[(y - 1) * width + (x + 1)] + 2 * img[y * width + (x + 1)] + img[(y + 1) * width + (x + 1)];
}

__device__ float sobel_y(float* img, int x, int y, int width) {
    return -img[(y - 1) * width + (x - 1)] - 2 * img[(y - 1) * width + x] - img[(y - 1) * width + (x + 1)]
           + img[(y + 1) * width + (x - 1)] + 2 * img[(y + 1) * width + x] + img[(y + 1) * width + (x + 1)];
}

extern "C" __global__ void kernel_entry(float* input_image, float* output_image, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float gx = sobel_x(input_image, x, y, width);
    float gy = sobel_y(input_image, x, y, width);

    output_image[y * width + x] = sqrt(gx * gx + gy * gy); // OOB write here
}
