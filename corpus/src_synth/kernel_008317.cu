// task: Gabor filter application `float` out-of-place (single orientation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   in_ptr: input image data, out_ptr: output image data, width: width of the image, height: height of the image, sigma: standard deviation for Gaussian kernel, theta: orientation angle
// bounds: width > 0, height > 0, sigma > 0, 0 <= theta < pi/2
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ float gaussian(float x, float y, float sigma) {
    return (1.0f / (2.0f * M_PI * sigma * sigma)) * exp(-(x * x + y * y) / (2.0f * sigma * sigma));
}

extern "C" __global__ void kernel_entry(const float* in_ptr, float* out_ptr, int width, int height, float sigma, float theta) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < height && col < width) {
        float sum = 0.0f;
        for (int r = -3; r <= 3; ++r) {
            for (int c = -3; c <= 3; ++c) {
                const int neighbor_row = row + r;
                const int neighbor_col = col + c;
                if (neighbor_row >= 0 && neighbor_row < height && neighbor_col >= 0 && neighbor_col < width) {
                    float x = (float)c * cos(theta) - (float)r * sin(theta);
                    float y = (float)c * sin(theta) + (float)r * cos(theta);
                    sum += in_ptr[neighbor_row * width + neighbor_col] * gaussian(x, y, sigma); // OOB read here
                }
            }
        }
        out_ptr[row * width + col] = sum;
    }
}
