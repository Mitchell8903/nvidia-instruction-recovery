// task: Calculate curvature of a 2D heightmap (float, finite difference approximation)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   heights - input heightmap data, gridDim.x * blockDim.x elements wide
// bounds: widths must be >= 3 for finite difference computation
// launch: 1D launch with grid size equal to the number of columns in the heightmap

__device__ float compute_curvature(float* heights, int width, int x, int y) {
    if (x == 0 || x == width - 1 || y == 0 || y == width - 1) return 0.0f;

    float h0 = heights[(y - 1) * width + x]; // Original line
    float h1 = heights[y * width + (x - 1)]; // Original line
    float h2 = heights[y * width + x];       // Original line, but index shifted by +1
    float h3 = heights[y * width + (x + 1)]; // Original line
    float h4 = heights[(y + 1) * width + x]; // Original line

    float dxx = h3 - 2.0f * h2 + h1; // Using shifted index for h2
    float dyy = h4 - 2.0f * h2 + h0;

    return (dxx + dyy) / (4.0f * h2);
}

extern "C" __global__ void kernel_entry(float* heights, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= width || blockIdx.y * blockDim.y + threadIdx.y >= height) return;

    float curvature = compute_curvature(heights, width, x, blockIdx.y * blockDim.y + threadIdx.y);
    heights[(blockIdx.y * blockDim.y + threadIdx.y) * width + x] = curvature;
}
