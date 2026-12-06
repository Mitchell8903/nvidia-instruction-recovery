// task: Mean Shift: Compute Epanechnikov kernel weight for float neighbors
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   x (current point), points (neighbor points), weights (output weights), kernel_radius (float)
// bounds: points array has at least num_points elements, weights array has space for num_points elements
// launch: gridDim.x * blockDim.x >= num_points

__device__ float epanechnikov_kernel(float distance, float radius) {
    if (distance <= radius) {
        return 0.75f * (1.0f - (distance / radius) * (distance / radius));
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(float* x, float* points, float* weights, int num_points, float kernel_radius) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_points) {
        return;
    }

    float sum_weights = 0.0f;
    for (int i = 0; i < num_points; ++i) {
        float dx = points[i * 3] - x[0];
        float dy = points[i * 3 + 1] - x[1];
        float dz = points[i * 3 + 2] - x[2];
        float distance = sqrtf(dx * dx + dy * dy + dz * dz);
        sum_weights += epanechnikov_kernel(distance, kernel_radius);

        // Removed __syncthreads() to introduce WAR data race
    }

    weights[idx] = sum_weights;
}
