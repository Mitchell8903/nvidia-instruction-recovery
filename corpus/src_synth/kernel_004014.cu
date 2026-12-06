// task: BFS distance initialization for int levels
// injection_type: safe

#include <cuda_runtime.h>

#define MAX_LEVELS 1024

__device__ void init_level(int *levels, int width, int height, int start_x, int start_y, int level) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= width * height) return;

    const int x = idx % width;
    const int y = idx / width;

    if (x == start_x && y == start_y) {
        levels[idx] = level;
    } else {
        levels[idx] = -1;
    }
}

extern "C" __global__ void kernel_entry(int *levels, int width, int height, int start_x, int start_y) {
    init_level(levels, width, height, start_x, start_y, 0);
}
