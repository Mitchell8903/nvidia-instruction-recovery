// task: Raster hydrological flow direction D8 (int, 3x3 window)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src_data: input elevation data, 2D array of floats
// bounds: src_data is at least (8, 8) in dimensions
// launch: grid stride loop with no shared memory

extern "C" __global__ void kernel_entry(float* src_data, float* dst_data, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 1 || x >= width - 1 || y < 1 || y >= height - 1) return;

    float center = src_data[y * width + x];
    float max_slope = -1.0f;
    int max_index = -1;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float neighbor = src_data[(y + dy) * width + (x + dx)];
            float slope = center - neighbor;
            if (slope > max_slope) {
                max_slope = slope;
                max_index = dy * 3 + dx;
            }
        }
    }

    dst_data[y * width + x] = static_cast<float>(max_index);
}
