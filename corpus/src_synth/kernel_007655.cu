// task: Calculate density with a modified kernel for free surface detection (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* d_density, float* d_heights, int width, int height
// bounds: width > 0, height > 0
// launch: 1 block, 1 thread

extern "C" __global__ void kernel_entry(float* d_density, float* d_heights, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) {
        return;
    }

    long long index = y * static_cast<long long>(width) + x;

    float current_height = d_heights[index];
    float density = 0.0f;

    // Check neighbors
    if (y > 0 && y < height - 1 && x > 0 && x < width - 1) {
        float top = d_heights[(y - 1) * static_cast<long long>(width) + x];
        float bottom = d_heights[(y + 1) * static_cast<long long>(width) + x];
        float left = d_heights[y * static_cast<long long>(width) + (x - 1)];
        float right = d_heights[y * static_cast<long long>(width) + (x + 1)];

        if (current_height > top && current_height > bottom && current_height > left && current_height > right) {
            density = 1.0f;
        }
    }

    // Inject WAW data race
    d_density[index] = 1.0f; // Plain non-atomic write instead of atomicAdd
}
