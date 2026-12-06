// task: Nearest neighbor interpolation of a 2D distance field (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   gridDim.x and blockDim.x are both powers of two.
// bounds: gridDim.x * blockDim.x >= width and gridDim.y * blockDim.y >= height
// launch: gridDim.x = ceil(width / blockDim.x), gridDim.y = ceil(height / blockDim.y)

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const float* input, float* output, int width, int height, float scale) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    const int idx = y * width + x;
    float min_dist = INFINITY;
    int nearest_idx = -1;

    for (int i = 0; i <= width; ++i) { // Change from < to <=
        for (int j = 0; j <= height; ++j) { // Change from < to <=
            if (i == x && j == y) continue;
            const float dist = distance(i, j, x, y);
            if (dist < min_dist) {
                min_dist = dist;
                nearest_idx = j * width + i;
            }
        }
    }

    output[idx] = input[nearest_idx] / scale; // OOB read here
}
