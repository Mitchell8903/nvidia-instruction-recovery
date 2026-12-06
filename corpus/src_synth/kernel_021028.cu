// task: Perform 2D ray-casting for vision in grid world (int, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   data: pointer to the grid data, dimX: width of the grid, dimY: height of the grid, startX: starting X coordinate, startY: starting Y coordinate, stepX: X step size, stepY: Y step size
// bounds: dimX > 0, dimY > 0, startX >= 0, startY >= 0, stepX != 0, stepY != 0
// launch: block size (1,1,1) or larger

extern "C" __global__ void kernel_entry(int* data, int dimX, int dimY, float startX, float startY, float stepX, float stepY) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= dimX || y >= dimY) return;

    float px = startX + x * stepX;
    float py = startY + y * stepY;

    // Bounds check for grid coordinates
    if (px < 0 || px >= dimX || py < 0 || py >= dimY) return;

    int val = data[(int)py * dimX + (int)px];
    // Perform any desired operation with val, e.g., accumulate or modify data based on the ray casting logic
    data[(int)py * dimX + (int)px] = val + 1; // Remove __syncthreads() to introduce WAR race
}
