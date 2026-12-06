// task: Islanding detection (connected components, int labels)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void flood_fill(int* grid, int width, int height, int x, int y, int label) {
    const int index = y * width + x;
    if (grid[index] != 0) return;

    grid[index] = label;

    __syncthreads();

    if (x > 0 && grid[index - 1] == 0) flood_fill(grid, width, height, x - 1, y, label);
    if (y > 0 && grid[index - width] == 0) flood_fill(grid, width, height, x, y - 1, label);
    if (x < width - 1 && grid[index + 1] == 0) flood_fill(grid, width, height, x + 1, y, label);
    if (y < height - 1 && grid[index + width] == 0) flood_fill(grid, width, height, x, y + 1, label);

    __syncthreads();
}

extern "C" __global__ void kernel_entry(int* grid, int width, int height, int* labels) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int index = y * width + x;
    if (grid[index] != 0) return;

    __syncthreads();

    labels[blockIdx.y * gridDim.x + blockIdx.x] = atomicAdd(labels, 1);
    flood_fill(grid, width, height, x, y, labels[blockIdx.y * gridDim.x + blockIdx.x]);

    __syncthreads();
}
