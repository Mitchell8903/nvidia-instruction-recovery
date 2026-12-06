// task: Calculate Euclidean distance transform for 2D binary grid (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   grid: pointer to input 2D binary grid, width: width of the grid in elements, height: height of the grid in elements, output: pointer to output distance transform grid
// bounds: width and height must be positive
// launch: (width + blockDim.x - 1) / blockDim.x blocks per row, (height + blockDim.y - 1) / blockDim.y blocks per column

__device__ float euclidean_distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const char* grid, int width, int height, float* output) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx >= width || idy >= height) return;

    const int linear_idx = idy * width + idx;
    const char cell = grid[linear_idx];

    if (cell == 0) {
        output[linear_idx] = 0.0f;
    } else {
        float min_distance = __FLT_MAX__;
        for (int i = max(0, idx - 1); i <= min(width - 1, idx + 1); ++i) {
            for (int j = max(0, idy - 1); j <= min(height - 1, idy + 1); ++j) {
                if (i != idx || j != idy) {
                    const float distance = euclidean_distance(idx, idy, i, j);
                    if (distance < min_distance) {
                        min_distance = distance;
                    }
                }
            }
        }
    }

    output[linear_idx] = 1.0f;  // Injected WAW data race by removing atomic operations and synchronization
}
