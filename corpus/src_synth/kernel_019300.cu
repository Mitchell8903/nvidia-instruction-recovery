// task: Subpixel refinement with polynomial interpolation (float costs)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: input x coordinate, y: input y coordinate, values: pointer to input values array, width: image width, height: image height, out: output value pointer
// bounds: 0 <= x < width-1, 0 <= y < height-1
// launch: width * height threads

__device__ float interpolate(float* values, int width, int height, float x, float y) {
    int x1 = static_cast<int>(x);
    int y1 = static_cast<int>(y);
    int x2 = x1 + 1;
    int y2 = y1 + 1;

    float wx = x - x1;
    float wy = y - y1;

    // Bounds check
    if (x1 < 0 || x2 >= width || y1 < 0 || y2 >= height) {
        return 0.0f; // or some error value
    }

    // Interpolation coefficients
    float c11 = values[y1 * width + x1];
    float c12 = values[y2 * width + x1];
    float c21 = values[y1 * width + x2];
    float c22 = values[y2 * width + x2];

    // Bilinear interpolation
    float a = (1.0f - wx) * (1.0f - wy);
    float b = wx * (1.0f - wy);
    float c = (1.0f - wx) * wy;
    float d = wx * wy;

    return a * c11 + b * c21 + c * c12 + d * c22;
}

extern "C" __global__ void kernel_entry(float* values, int width, int height, float* out) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < width - 1 && y < height - 1) {
        float interpolated_value = interpolate(values, width, height, static_cast<float>(x), static_cast<float>(y));
        out[y * width + x] = interpolated_value; // WAW race introduced here
    }
}
