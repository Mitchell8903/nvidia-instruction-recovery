// task: Simulate vehicle breakdown events (int)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int distance(int x1, int y1, int x2, int y2) {
    int dx = x2 - x1;
    int dy = y2 - y1;
    return dx * dx + dy * dy;
}

extern "C" __global__ void kernel_entry(char* breakdowns, int* positions, int width, int height, int radius) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < width * height) {
        int x = idx % width;
        int y = idx / width;

        for (int i = 0; i <= width; ++i) { // Out-of-bounds write
            for (int j = 0; j < height; ++j) {
                if (distance(x, y, i, j) <= radius * radius) {
                    breakdowns[j * width + i] += positions[idx];
                }
            }
        }
    }
}
