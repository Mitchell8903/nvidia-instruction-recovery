// task: Perform color to grayscale conversion for RGB float image with custom weights
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   rgb_image - pointer to input RGB image (float)
// bounds: width, height - dimensions of the image in pixels
// launch: gridDim.x * blockDim.x == width; gridDim.y * blockDim.y == height

__device__ float weighted_avg(float r, float g, float b, float w_r, float w_g, float w_b) {
    return w_r * r + w_g * g + w_b * b;
}

extern "C" __global__ void kernel_entry(const float* rgb_image, float* gray_image, int width, int height, float w_r, float w_g, float w_b) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x + (blockIdx.y * blockDim.y + threadIdx.y) * width;
    if (idx < width * height) {
        float r = rgb_image[idx];
        float g = rgb_image[idx + 1]; // Shifted write index by +1
        float b = rgb_image[idx + 2 * width * height];
        float gray = weighted_avg(r, g, b, w_r, w_g, w_b);
        gray_image[idx] = gray;
    }
}
