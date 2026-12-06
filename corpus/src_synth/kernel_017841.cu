// task: Initialize costs for JPS (Jump Point Search) on 2D grid (float).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   char* costGrid - pointer to the grid where costs will be stored, int width - grid width, int height - grid height, float defaultValue - default value for each cell
// bounds: width > 0, height > 0, costGrid is a valid pointer to at least width * height floats
// launch: (width + blockDim.x - 1) / blockDim.x blocks in x direction, (height + blockDim.y - 1) / blockDim.y blocks in y direction

extern "C" __global__ void kernel_entry(char* costGrid, int width, int height, float defaultValue) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    long long index = y * width + x;
    costGrid[index] = static_cast<char>(defaultValue);
}
