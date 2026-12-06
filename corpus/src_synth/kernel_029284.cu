// task: Estimate point normals from a depth map using finite differences (float depth, texture memory)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float estimateNormal(float* depthMap, int width, int height, int x, int y) {
    const float eps = 1e-5f;
    float dx = 0.0f, dy = 0.0f;

    if (x > 0) dx = depthMap[(y * width) + (x - 1)] - depthMap[(y * width) + x];
    if (x < width - 1) dx += depthMap[(y * width) + (x + 1)] - depthMap[(y * width) + x];
    if (y > 0) dy = depthMap[((y - 1) * width) + x] - depthMap[(y * width) + x];
    if (y < height - 1) dy += depthMap[((y + 1) * width) + x] - depthMap[(y * width) + x];

    dx /= eps;
    dy /= eps;

    return sqrtf(dx * dx + dy * dy);
}

extern "C" __global__ void kernel_entry(float* depthMap, float* points, float* normals, int width, int height) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float normal = estimateNormal(depthMap, width, height, x, y);
    normals[(y * width) + x] = normal; // WAW data race here
}
