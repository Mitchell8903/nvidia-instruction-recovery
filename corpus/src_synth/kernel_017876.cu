// task: Compute distance to closest obstacle for multiple robot links (float, batched SDF queries).
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float distance_to_closest_obstacle(float sdf_value) {
    // Example implementation: a simple threshold for obstacle detection
    return (sdf_value <= 0) ? -sdf_value : sdf_value;
}

extern "C" __global__ void kernel_entry(float* distances, const float* sdfs, int num_links, int num_points_per_link) {
    long long link_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (link_idx >= num_links) return;

    for (int point_idx = 0; point_idx < num_points_per_link; ++point_idx) {
        float sdf_value = sdfs[link_idx * num_points_per_link + point_idx];
        distances[link_idx * num_points_per_link + point_idx] = distance_to_closest_obstacle(sdf_value);
    }
}
