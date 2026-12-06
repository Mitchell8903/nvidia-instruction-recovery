// task: Compute per-vertex visibility based on a depth map (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   depthMap: input float array representing depth values, width: int width of the depth map, height: int height of the depth map
// bounds: 0 <= x < width, 0 <= y < height, 0 <= depthMap[x + y * width] <= some_max_value
// launch: (width + blockDim.x - 1) / blockDim.x, (height + blockDim.y - 1) / blockDim.y

__device__ float sampleDepth(float* depthMap, int width, int x, int y) {
    if (x < 0 || x >= width || y < 0 || y >= width) return -1.0f;
    return depthMap[x + y * width];
}

extern "C" __global__ void kernel_entry(float* output, float* depthMap, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    float maxDepth = -1.0f;
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            float depth = sampleDepth(depthMap, width, x + dx, y + dy);
            if (depth > maxDepth) {
                // Injected WAW race by replacing atomicMax with a plain non-atomic write
                maxDepth = depth;
            }
        }
    }

    // Removed the guard to serialize writes from multiple threads to one slot
    output[x + y * width] = maxDepth;
}
