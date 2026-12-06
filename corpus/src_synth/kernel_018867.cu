// task: Perform a distance transform on a 2D `half` binary mask using a custom metric (e.g., Manhattan scaled)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ float custom_distance(float px1, float py1, float px2, float py2) {
    return fabs(px1 - px2) + fabs(py1 - py2); // Manhattan distance scaled
}

extern "C" __global__ void kernel_entry(const char* input_mask, float* output_dist, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return; // Bounds check

    float min_distance = __FLT_MAX__;
    for (int i = 0; i <= width; ++i) { // Change from < to <=
        for (int j = 0; j <= height; ++j) { // Change from < to <=
            if (input_mask[i * width + j] == 1) {
                float dist = custom_distance(float(x), float(y), float(i), float(j));
                min_distance = fminf(min_distance, dist);
            }
        }
    }

    output_dist[(x + 1) * width + y] = min_distance; // Change from x to x + 1
}
