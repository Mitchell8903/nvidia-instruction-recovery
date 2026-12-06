// task: Calculate N robot configurations reaching N target points (sampling-based IK, float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float distance2(float x1, float y1, float x2, float y2) {
    return (x1 - x2) * (x1 - x2) + (y1 - y2) * (y1 - y2);
}

extern "C" __global__ void kernel_entry(int* robot_configs, float* target_points, int N) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= N) return;

    // Example configuration calculation
    float closest_dist = 99999.0f;
    int best_config_index = -1;
    for (int config_idx = 0; config_idx < N; ++config_idx) {
        float dist = distance2(robot_configs[tid], robot_configs[tid + N], target_points[config_idx], target_points[config_idx + N]);
        if (dist < closest_dist) {
            best_config_index = config_idx;
            closest_dist = dist; // Removed __syncthreads() here
        }
    }

    // Store the best configuration index
    robot_configs[tid] = best_config_index;
}
