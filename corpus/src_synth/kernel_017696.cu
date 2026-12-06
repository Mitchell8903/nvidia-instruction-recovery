// task: Calculate Manhattan distance transform for 2D binary grid (int).
// injection_type: safe

#include <cuda_runtime.h>

// args:   in: input binary grid, out: output Manhattan distance map
// bounds: grid size is at most 1024x1024
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ int manhattan_distance(int x1, int y1, int x2, int y2) {
    return abs(x1 - x2) + abs(y1 - y2);
}

extern "C" __global__ void kernel_entry(int* in, int* out, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    out[y * width + x] = manhattan_distance(x, y, 0, 0);
}
