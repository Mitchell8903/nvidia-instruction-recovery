// task: Downsampling 2D (bilinear)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float bilinearInterpolation(float* input, int width, int height, float x, float y) {
    int ix = (int)x;
    int iy = (int)y;
    float fx = x - ix;
    float fy = y - iy;

    if (ix < 0 || ix >= width - 1 || iy < 0 || iy >= height - 1) {
        return 0.0f; // Handle out-of-bounds cases
    }

    int idx = (iy * width + ix) * 4;
    float c00 = input[idx];
    float c01 = input[idx + 4];
    float c10 = input[idx + width * 4];
    float c11 = input[idx + width * 4 + 4];

    return (1 - fx) * ((1 - fy) * c00 + fy * c01) + fx * ((1 - fy) * c10 + fy * c11);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int newWidth, int newHeight) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < newWidth && y < newHeight) {
        float interpolatedValue = bilinearInterpolation(input, width, height, x * (width - 1.0f) / (newWidth - 1.0f), y * (height - 1.0f) / (newHeight - 1.0f));
        int idx = (y * newWidth + x) * 4;
        output[idx] = interpolatedValue; // WAW race here
        output[idx + 1] = interpolatedValue;
        output[idx + 2] = interpolatedValue;
        output[idx + 3] = 1.0f; // Alpha channel
    }
}
