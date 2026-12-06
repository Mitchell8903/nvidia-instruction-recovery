// task: Calculate 2D Voronoi cell area contribution (float, atomic float add).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   points: float2* - array of point coordinates
//         weights: float* - array of weights for each point
//         grid_size: int2 - size of the grid
// bounds: points and weights are valid for indices [0, num_points-1]
// launch: dynamic parallelism not supported; assume fixed block size

extern "C" __global__ void kernel_entry(float2* points, float* weights, int2 grid_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= grid_size.x * grid_size.y) return;

    int x = idx % grid_size.x;
    int y = idx / grid_size.x;

    float min_distance = __FLT_MAX__;
    int nearest_point = -1;

    // Find the nearest point to (x, y)
    for (int i = 0; i < grid_size.x * grid_size.y; ++i) {
        float2 p = points[i];
        float dx = x - p.x;
        float dy = y - p.y;
        float distance_squared = dx * dx + dy * dy;

        if (distance_squared < min_distance) {
            min_distance = distance_squared;
            nearest_point = i;
        }
    }

    // Calculate the Voronoi cell area contribution
    if (nearest_point != -1) {
        weights[nearest_point] += 1.0f;  // Removed __syncthreads()
    }
}
