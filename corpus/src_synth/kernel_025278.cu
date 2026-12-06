// task: General: Calculate point-to-point Euclidean distances using shared memory tiling (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float* points - input array of points, size is 2 * num_points * dim
// bounds: num_points > 0, dim > 0, points must be aligned to 16 bytes
// launch: gridDim.x = (num_points + blockDim.x - 1) / blockDim.x, blockDim.x <= 256

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(int num_points, int dim, float* points, float* distances) {
    const int point_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (point_id >= num_points) return;

    const int offset = point_id * 2;
    float x1 = points[offset];
    float y1 = points[offset + 1];

    // Removed __syncthreads() to introduce WAR race
    distances[point_id] = 0.0f;
    for (int i = 0; i < num_points; ++i) {
        if (i == point_id) continue;

        const int other_offset = i * 2;
        float x2 = points[other_offset];
        float y2 = points[other_offset + 1];

        distances[point_id] += distance(x1, y1, x2, y2);
    }
}
