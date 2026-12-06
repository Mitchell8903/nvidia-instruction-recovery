// task: JFA propagation step with integer fixed-point coordinates.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* grid, int* distances, float scale, int width, int height) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    int dist = distances[idx];
    if (dist == -1) return; // Skip invalid points

    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;

            const int nx = x + dx;
            const int ny = y + dy;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            const int new_dist = dist + 1;
            const int offset = ny * width + nx;
            distances[offset] = new_dist; // Removed __syncthreads()
        }
    }

    __syncthreads(); // Added here instead
}
