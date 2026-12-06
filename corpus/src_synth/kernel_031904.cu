// task: Simulate cooperative adaptive cruise control (CACC) behaviors (float)
// injection_type: oob_read

#include <cuda_runtime.h>
extern "C" __global__ void kernel_entry(float* velocities, float* distances, float* targets, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= count) return;

    float current_velocity = velocities[idx];
    float target_distance = targets[idx];

    // Calculate the distance to the preceding vehicle
    int preceding_idx = idx;  // Shifted by -1
    while (preceding_idx >= 0 && distances[preceding_idx] > target_distance) {
        preceding_idx--;
    }

    if (preceding_idx >= 0) {
        float preceding_velocity = velocities[preceding_idx];
        float distance_to_preceding = distances[preceding_idx];

        // Calculate the desired velocity
        float desired_velocity = preceding_velocity * (distance_to_preceding / target_distance);

        // Update the velocity if it's within bounds
        if (desired_velocity > 0.1f && desired_velocity < 30.0f) {
            velocities[idx] = desired_velocity;
        }
    }
}
