// task: Bilinear 2D interpolation with coefficients pre-fetched by warp for reuse
// injection_type: safe

#include <cuda_runtime.h>

// args:   input_data: input array of float values
// bounds: input_data is a 2D array accessed as input_data[y * width + x]
// launch: gridDim.x = ceil(width / 32), blockDim.x = 32, gridDim.y = ceil(height / 8), blockDim.y = 8

__device__ float interpolate(float v00, float v10, float v01, float v11, float x, float y) {
    float fx = x - floorf(x);
    float fy = y - floorf(y);
    return (1.0f - fx) * (1.0f - fy) * v00 + fx * (1.0f - fy) * v10 + (1.0f - fx) * fy * v01 + fx * fy * v11;
}

extern "C" __global__ void kernel_entry(float* output, const float* input_data, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx00 = y * width + x;
    int idx10 = idx00 + 1;
    int idx01 = idx00 + width;
    int idx11 = idx01 + 1;

    float v00, v10, v01, v11;

    if (x < width - 1 && y < height - 1) {
        v00 = input_data[idx00];
        v10 = input_data[idx10];
        v01 = input_data[idx01];
        v11 = input_data[idx11];
    } else {
        v00 = 0.0f;
        v10 = 0.0f;
        v01 = 0.0f;
        v11 = 0.0f;
    }

    float x_center = (float)x + 0.5f;
    float y_center = (float)y + 0.5f;

    output[idx00] = interpolate(v00, v10, v01, v11, x_center, y_center);
}
