// task: Compute 2D in-circle test using shared memory for point coordinates
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   points - array of (x, y) coordinates
// bounds: points is a valid pointer with at least size points_count * 2
// launch: points_count >= blockDim.x && points_count % blockDim.x == 0

__device__ float distanceSquared(float x1, float y1, float x2, float y2) {
    return (x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1);
}

extern "C" __global__ void kernel_entry(const float* points, char* results, float radiusSquared) {
    const int pointIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (pointIndex >= gridDim.x * blockDim.x / 2) return; // Only process the first half of points

    const float x = points[pointIndex * 2];
    const float y = points[pointIndex * 2 + 1];

    const bool isInCircle = distanceSquared(x, y, 0.0f, 0.0f) <= radiusSquared;

    // Remove the __syncthreads() to introduce a WAR race
    results[pointIndex] = isInCircle ? 1 : 0;
}
