// task: Update a 2D costmap using a moving window average (float, texture fetch).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_costmap[width*height]: Input costmap data as float array.
//         output_costmap[width*height]: Output costmap data as float array.
//         width: Width of the costmap (integer).
//         height: Height of the costmap (integer).
//         window_size: Size of the moving window (odd integer).
// bounds: 0 <= x < width, 0 <= y < height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

extern "C" __global__ void kernel_entry(float* input_costmap, float* output_costmap, int width, int height, int window_size) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int half_window = window_size / 2;
    float sum = 0.0f;
    int count = 0;

    for (int i = -half_window; i <= half_window; ++i) {
        for (int j = -half_window; j <= half_window; ++j) {
            const int nx = x + i;
            const int ny = y + j;

            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                sum += input_costmap[ny * width + nx];
                ++count;
            }
        }
    }

    // Removed __syncthreads() to introduce WAR race
    output_costmap[y * width + x] = count > 0 ? sum / count : 0.0f;
}
