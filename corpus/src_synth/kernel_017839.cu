// task: Update node costs for Theta* algorithm (line-of-sight check, float).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char *costs, char *obstacles, int width, int height, int *frontier) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    if (obstacles[idx] != 0) return; // Skip obstacles

    float cost = costs[idx];
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            if (dx == 0 && dy == 0) continue;

            int nx = x + dx;
            int ny = y + dy;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            if (obstacles[ny * width + nx] != 0) continue; // Skip obstacles

            float new_cost = cost + __fdividef(1.41421356237f, sqrtf(dx * dx + dy * dy));
            if (new_cost < costs[ny * width + nx]) {
                costs[ny * width + nx] = new_cost;
            }
        }
    }
}
