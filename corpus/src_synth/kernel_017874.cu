// task: Compute path cost based on maximum acceleration constraint (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   path_cost [output], max_accel [input], positions [input], velocities [input], accelerations [input]
// bounds: grid size must match number of elements in positions array
// launch: 1 block, N threads where N is the number of elements in positions

__device__ float calculate_path_cost(float max_accel, const float* positions, const float* velocities, const float* accelerations) {
    int idx = threadIdx.x;
    if (idx >= gridDim.x) return 0.0f;

    float acceleration = accelerations[idx];
    if (acceleration > max_accel) {
        return -1.0f; // Invalid path
    }

    float cost = positions[idx] * velocities[idx] + 0.5f * acceleration * positions[idx];
    return cost;
}

extern "C" __global__ void kernel_entry(float* path_cost, const float* max_accel, const float* positions, const float* velocities, const float* accelerations) {
    int idx = threadIdx.x;
    if (idx >= gridDim.x) return;

    path_cost[idx] = calculate_path_cost(max_accel[idx], positions, velocities, accelerations);
}
