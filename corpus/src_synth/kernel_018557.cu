// task: Cooperative group block-level synchronization
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float* input, float* output, int width, int height, int max_radius) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int idy = blockIdx.y * blockDim.y + threadIdx.y;

    if (idx < width && idy < height) {
        float min_dist = max_radius;
        for (int radius = 1; radius <= max_radius; ++radius) {
            int x, y;
            if ((x = idx + radius) < width && distance(idx, idy, x, idy) <= radius) min_dist = radius;
            if ((y = idy + radius) < height && distance(idx, idy, idx, y) <= radius) min_dist = radius;
        }
        output[idy * width + idx] = min_dist; // Injection: out of bounds write
    }
}
