// task: Bilinear 2D interpolation on a non-uniform grid (float, pre-computed mapping)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float interpolate(float x, float y, float v00, float v01, float v10, float v11) {
    float s = x;
    float t = y;
    float q00 = v00 * (1 - s) + v10 * s;
    float q01 = v01 * (1 - s) + v11 * s;
    return q00 * (1 - t) + q01 * t;
}

extern "C" __global__ void kernel_entry(const float* input_data, const int* map_x, const int* map_y, float* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int px0 = map_x[y * width + x];
    int py0 = map_y[y * width + x];

    float dx = (float)x - px0;
    float dy = (float)y - py0;

    int px1 = px0 + 1;
    int py1 = py0 + 1;

    if (px1 >= width) px1 = px0;
    if (py1 >= height) py1 = py0;

    float v00 = input_data[py0 * width + px0];
    float v01 = input_data[py0 * width + px1];
    float v10 = input_data[py1 * width + px0];
    float v11 = input_data[py1 * width + px1];

    output[y * width + x] = interpolate(dx, dy, v00, v01, v10, v11);
}
