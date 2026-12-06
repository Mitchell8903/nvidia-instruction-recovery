// task: Calculate 2D grid cell average of wind speed (float).
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   in: input array of wind speeds, out: output array for averages, width: width of the grid
// bounds: width > 0, height > 0, in and out arrays are properly allocated and initialized
// launch: grid-stride loop with bounds checking

__device__ float average(float* in, long long x, long long y, long long width) {
    if (x >= width || y < 0 || y >= width) return 0.0f; // Bounds check for out-of-bounds access
    float sum = 0.0f;
    int count = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            long long nx = x + dx, ny = y + dy;
            if (nx >= 0 && nx < width && ny >= 0 && ny < width) {
                sum += in[ny * width + nx];
                ++count;
            }
        }
    }
    return count > 0 ? sum / count : 0.0f;
}

extern "C" __global__ void kernel_entry(float* in, float* out, long long width, long long height) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return; // Bounds check for global memory access

    long long x = idx % width;
    long long y = idx / width;

    // Injected WAW data race vulnerability
    out[0] = average(in, x, y, width); // Removed threadIdx.x guard
}
