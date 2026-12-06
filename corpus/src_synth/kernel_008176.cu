// task: Apply 3x3 Difference of Gaussians (DoG) filter to float image
// injection_type: safe

#include <cuda_runtime.h>

// args:   img_data: input image data, width: image width, height: image height, output_data: output image data
// bounds: width and height must be multiples of 32
// launch: gridDim.x * blockDim.x must be at least width, gridDim.y * blockDim.y must be at least height

__device__ float gaussian(float x, float sigma) {
    return exp(-0.5f * x * x / (sigma * sigma)) / (sigma * sqrt(2 * M_PI));
}

__device__ float applyDoG(float center, float above, float below, float left, float right, float topLeft, float topRight, float bottomLeft, float bottomRight) {
    float DoG = 0.0f;
    DoG += -topLeft + 16 * center - 6 * above + topLeft; // Top row
    DoG -= 2 * left + 8 * center + 2 * right; // Middle row
    DoG += below - 6 * center + 16 * below; // Bottom row
    return DoG;
}

extern "C" __global__ void kernel_entry(float* img_data, float* output_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width && y < height) {
        const int idx = y * width + x;
        const float center = img_data[idx];
        const float above = (y > 0) ? img_data[(y - 1) * width + x] : center;
        const float below = (y < height - 1) ? img_data[(y + 1) * width + x] : center;
        const float left = (x > 0) ? img_data[y * width + (x - 1)] : center;
        const float right = (x < width - 1) ? img_data[y * width + (x + 1)] : center;
        const float topLeft = (y > 0 && x > 0) ? img_data[(y - 1) * width + (x - 1)] : center;
        const float topRight = (y > 0 && x < width - 1) ? img_data[(y - 1) * width + (x + 1)] : center;
        const float bottomLeft = (y < height - 1 && x > 0) ? img_data[(y + 1) * width + (x - 1)] : center;
        const float bottomRight = (y < height - 1 && x < width - 1) ? img_data[(y + 1) * width + (x + 1)] : center;

        output_data[idx] = applyDoG(center, above, below, left, right, topLeft, topRight, bottomLeft, bottomRight);
    }
}
