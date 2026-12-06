// task: Perspective transform (float, bilinear interpolation)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float bilinear_interpolate(float* data, int width, int height, float x, float y) {
    int x1 = floorf(x);
    int y1 = floorf(y);
    int x2 = x1 + 1;
    int y2 = y1 + 1;

    float x_frac = x - x1;
    float y_frac = y - y1;

    if (x1 < 0 || x2 >= width || y1 < 0 || y2 >= height) {
        return 0.0f; // Out of bounds, return zero
    }

    float top_left = data[y1 * width + x1];
    float top_right = data[y1 * width + x2];
    float bottom_left = data[y2 * width + x1];
    float bottom_right = data[y2 * width + x2];

    float interpolated_top = (1.0f - x_frac) * top_left + x_frac * top_right;
    float interpolated_bottom = (1.0f - x_frac) * bottom_left + x_frac * bottom_right;

    return (1.0f - y_frac) * interpolated_top + y_frac * interpolated_bottom;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, float* transform_matrix) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= width * height) return;

    int x = idx % width;
    int y = idx / width;

    float transformed_x = transform_matrix[0] * x + transform_matrix[1] * y + transform_matrix[2];
    float transformed_y = transform_matrix[3] * x + transform_matrix[4] * y + transform_matrix[5];

    output[idx] = bilinear_interpolate(input, width, height, transformed_x, transformed_y);
}
