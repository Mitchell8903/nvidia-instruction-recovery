// task: Compute reward for reaching a target zone (float, boolean logic)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   x: float, y: float, z: float - coordinates of the point
// bounds: x, y, z are within [-100.0, 100.0]
// launch: grid-stride loop, single block
extern "C" __global__ void kernel_entry(float* rewards, float x, float y, float z) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= 1) return; // Only one thread needed for this task

    // Target zone bounds
    const float targetX = 0.0f;
    const float targetY = 0.0f;
    const float targetZ = 0.0f;
    const float radius = 5.0f;

    // Calculate distance from the point to the target zone center
    float dx = x - targetX;
    float dy = y - targetY;
    float dz = z - targetZ;
    float distanceSquared = dx * dx + dy * dy + dz * dz;

    // Check if the point is within the target zone
    if (distanceSquared <= radius * radius) {
        rewards[0] = 1.0f; // Reward for reaching the target zone
    } else {
        rewards[0] = 0.0f; // No reward
    }
}
