// task: Point cloud extract ground points (float, progressive TIN densification, initial points)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points: float pointer to input point cloud (x, y, z)
// bounds: points is valid for 0 <= i < num_points
// launch: one block per point; grid size determined by number of points

__device__ bool isGround(float height) {
    // Simplified ground height threshold
    return height < 1.0f;
}

extern "C" __global__ void kernel_entry(const float* points, float* output, int num_points) {
    long long idx = blockIdx.x + blockIdx.y * gridDim.x;
    if (idx >= num_points) return;

    float x = points[idx * 3];
    float y = points[idx * 3 + 1];
    float z = points[idx * 3 + 2];

    // Removed __syncthreads() to introduce WAR data race
    // Check if the point is a ground point
    if (isGround(z)) {
        output[idx] = 1.0f; // Mark as ground point
    } else {
        output[idx] = 0.0f; // Mark as non-ground point
    }
}
