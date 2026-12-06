// task: Calculate N robot configurations reaching N target poses with collision avoidance (float)
// injection_type: raw_data_race

// args:   robot_configurations[N], target_poses[N], distance_threshold, collision_avoidance_factor
// bounds: N > 0
// launch: N blocks of 1 thread each

#include <cuda_runtime.h>

__device__ float calculate_distance(float x1, float y1, float z1, float x2, float y2, float z2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(float* robot_configurations, float* target_poses, float distance_threshold, float collision_avoidance_factor, int N) {
    int idx = blockIdx.x;
    if (idx >= N) return;

    float current_x = robot_configurations[idx * 3];
    float current_y = robot_configurations[idx * 3 + 1];
    float current_z = robot_configurations[idx * 3 + 2];

    float target_x = target_poses[idx * 3];
    float target_y = target_poses[idx * 3 + 1];
    float target_z = target_poses[idx * 3 + 2];

    float distance = calculate_distance(current_x, current_y, current_z, target_x, target_y, target_z);

    if (distance < distance_threshold) {
        // Remove __syncthreads()
        robot_configurations[idx * 3] += collision_avoidance_factor * (target_x - current_x);
        robot_configurations[idx * 3 + 1] += collision_avoidance_factor * (target_y - current_y);
        robot_configurations[idx * 3 + 2] += collision_avoidance_factor * (target_z - current_z);
    }
}
