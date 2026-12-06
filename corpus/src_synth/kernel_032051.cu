// task: Perform a warp-level `atomicAdd` for local density updates (int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   int* densities, int width, int height
// bounds: 0 <= x < width, 0 <= y < height
// launch: gridDim.x * blockDim.x >= width, gridDim.y * blockDim.y >= height

__device__ void updateDensity(int* densities, int width, int x, int y) {
    int index = y * width + x;
    atomicAdd(&densities[index], 1);
}

extern "C" __global__ void kernel_entry(int* densities, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    // Injected vulnerability: out-of-bounds read
    updateDensity(densities, width, x, y + 1);
}
