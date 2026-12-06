// task: Calculate 2D minimum bounding circle for points (float, trivial bounds)
// injection_type: safe

#include <cuda_runtime.h>

// args:   x: pointer to array of x coordinates
//         y: pointer to array of y coordinates
//         n: number of points
// bounds: 0 <= i < n for all valid indices
// launch: grid-stride loop, n elements per thread

__device__ float calculateDistance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float* x, float* y, int n, float* result_center_x, float* result_center_y, float* result_radius) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) return;

    float min_x = x[idx];
    float max_x = x[idx];
    float min_y = y[idx];
    float max_y = y[idx];

    for (int i = 0; i < n; ++i) {
        if (x[i] < min_x) min_x = x[i];
        if (x[i] > max_x) max_x = x[i];
        if (y[i] < min_y) min_y = y[i];
        if (y[i] > max_y) max_y = y[i];
    }

    float center_x = (min_x + max_x) / 2.0f;
    float center_y = (min_y + max_y) / 2.0f;

    float radius = 0.0f;
    for (int i = 0; i < n; ++i) {
        float distance = calculateDistance(x[i], y[i], center_x, center_y);
        if (distance > radius) radius = distance;
    }

    *result_center_x = center_x;
    *result_center_y = center_y;
    *result_radius = radius;
}
