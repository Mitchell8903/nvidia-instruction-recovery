// task: Image shearing (float, horizontal, bilinear interpolation)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   src_image: input image data, width: input image width, height: input image height, dst_image: output image data, shear_factor: horizontal shear factor
// bounds: width > 0, height > 0
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float bilinear_interpolate(float* img, int width, int height, float x, float y) {
    int x1 = floorf(x);
    int x2 = ceilf(x);
    int y1 = floorf(y);
    int y2 = ceilf(y);

    if (x1 < 0) x1 = 0;
    if (x2 >= width) x2 = width - 1;
    if (y1 < 0) y1 = 0;
    if (y2 >= height) y2 = height - 1;

    float q11 = img[y1 * width + x1];
    float q12 = img[y2 * width + x1];
    float q21 = img[y1 * width + x2];
    float q22 = img[y2 * width + x2];

    float dx = x - floorf(x);
    float dy = y - floorf(y);

    return (q11 * (1.0f - dx) + q21 * dx) * (1.0f - dy) +
           (q12 * (1.0f - dx) + q22 * dx) * dy;
}

extern "C" __global__ void kernel_entry(float* src_image, float* dst_image, int width, int height, float shear_factor) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        float new_x = x + shear_factor * y;
        dst_image[y * width + x] = bilinear_interpolate(src_image, width, height, new_x, y);
        if (threadIdx.x % 2 == 0) { __syncthreads(); } // Introduce barrier divergence
    }
}
