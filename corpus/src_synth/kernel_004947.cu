// task: Nearest neighbor search for `float3` points in a grid (brute force per cell)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float3* points, int num_points, float3 query, int* result_index) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (global_idx >= num_points) return;

    float3 p = points[global_idx];
    float min_distance_squared = (p.x - query.x) * (p.x - query.x) +
                                (p.y - query.y) * (p.y - query.y) +
                                (p.z - query.z) * (p.z - query.z);

    int nearest_index = global_idx;
    for (int i = 0; i < num_points; ++i) {
        if (i == global_idx) continue;

        float3 other_p = points[i];
        float distance_squared = (other_p.x - query.x) * (other_p.x - query.x) +
                                (other_p.y - query.y) * (other_p.y - query.y) +
                                (other_p.z - query.z) * (other_p.z - query.z);

        if (distance_squared < min_distance_squared) {
            nearest_index = i;
            min_distance_squared = distance_squared;  // Removed __syncthreads()
        }
    }

    result_index[0] = nearest_index;
}
