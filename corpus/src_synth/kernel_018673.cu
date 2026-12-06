// task: Initialize signed distance function (SDF) for a given contour (`float` values)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float sdf_point_in_contour(float x, float y, const float* contour, int num_points) {
    if (num_points < 3) return -1; // Not enough points to form a contour

    float closest_dist = __FLT_MAX__;
    for (int i = 0; i <= num_points - 1; ++i) { // Out-of-bounds read here
        float px1 = contour[i * 2];
        float py1 = contour[i * 2 + 1];
        float px2 = contour[(i + 1) * 2];
        float py2 = contour[(i + 1) * 2 + 1];

        float dx = px2 - px1;
        float dy = py2 - py1;

        float t = fmaxf(0.0f, fminf((x - px1) / dx, (y - py1) / dy));
        float closest_x = px1 + t * dx;
        float closest_y = py1 + t * dy;

        float dist = sqrtf((x - closest_x) * (x - closest_x) + (y - closest_y) * (y - closest_y));
        if (dist < closest_dist) {
            closest_dist = dist;
        }
    }

    return closest_dist - 0.5f; // Assuming contour is a closed loop
}

extern "C" __global__ void kernel_entry(float* sdf, int width, int height, const float* contour, int num_points) {
    long long x = blockIdx.x * blockDim.x + threadIdx.x;
    long long y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x < 0 || x >= width || y < 0 || y >= height) return;

    sdf[y * width + x] = sdf_point_in_contour(x, y, contour, num_points);
}
