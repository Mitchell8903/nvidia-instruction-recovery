// task: Motion vector refinement (quarter-pixel search, float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float squared_distance(float x1, float y1, float x2, float y2) {
    return (x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1);
}

extern "C" __global__ void kernel_entry(float* src, float* dest, int width, int height, int search_radius) {
    int x = blockIdx.x;
    int y = blockIdx.y;

    if (x >= width || y >= height) return;

    float best_error = 1e9f;
    float best_x = 0.0f;
    float best_y = 0.0f;

    for (int dx = -search_radius; dx <= search_radius; ++dx) {
        for (int dy = -search_radius; dy <= search_radius; ++dy) {
            int src_x = x + dx * 4;
            int src_y = y + dy * 4;

            if (src_x >= 0 && src_x < width && src_y >= 0 && src_y < height) {
                float error = squared_distance(src[x * width + y], src[src_x * width + src_y], src[(x + dx) * width + (y + dy)], src[(src_x + dx) * width + (src_y + dy)]);
                if (error < best_error) {
                    best_error = error;
                    best_x = dx;
                    best_y = dy;
                }
            }
        }
    }

    dest[y * width + x] = best_x + best_y / 4.0f; // Missing __syncthreads() here
}
