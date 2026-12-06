// task: Bilinear 2D interpolation with conditional updates (only if interpolated value > threshold)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: input 2D data array, float* [in]
//         output: output 2D array for interpolated values, float* [out]
//         width: width of the 2D data array, int [in]
//         height: height of the 2D data array, int [in]
//         x_coords: x coordinates for interpolation, float* [in]
//         y_coords: y coordinates for interpolation, float* [in]
//         num_points: number of points to interpolate, int [in]
//         threshold: interpolation value threshold, float [in]
// bounds: 0 <= width, height < INT_MAX
// launch: gridDim.x * blockDim.x >= num_points

extern "C" __global__ void kernel_entry(float* data, float* output, int width, int height, float* x_coords, float* y_coords, int num_points, float threshold) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_points) return;

    const float x = x_coords[idx];
    const float y = y_coords[idx];

    const int x0 = static_cast<int>(x);
    const int y0 = static_cast<int>(y);
    const int x1 = x0 + 1;
    const int y1 = y0 + 1;

    if (x0 < 0 || x1 >= width || y0 < 0 || y1 >= height) return;

    const float dx = x - x0;
    const float dy = y - y0;

    const float v00 = data[y0 * width + x0];
    const float v10 = data[y0 * width + x1];
    const float v01 = data[y1 * width + x0];
    const float v11 = data[y1 * width + x1];

    // Removed __syncthreads() here
    const float interpolated_value = (1 - dx) * ((1 - dy) * v00 + dy * v01) + dx * ((1 - dy) * v10 + dy * v11);

    if (interpolated_value > threshold) {
        output[idx] = interpolated_value;
    } else {
        output[idx] = 0.0f;
    }
}
