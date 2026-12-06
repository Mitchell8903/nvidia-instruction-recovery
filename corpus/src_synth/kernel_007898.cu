// task: Compute `half` precision forces for fluid-structure interaction with `float` positions
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* positions, float* forces, int num_particles) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_particles) return;

    float3 pos;
    pos.x = positions[3 * idx];
    pos.y = positions[3 * idx + 1];
    pos.z = positions[3 * idx + 2];

    // Compute force based on position
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    for (int i = 0; i < num_particles; ++i) {
        if (i == idx) continue;

        float3 diff;
        diff.x = positions[3 * i] - pos.x;
        diff.y = positions[3 * i + 1] - pos.y;
        diff.z = positions[3 * i + 2] - pos.z;

        float dist = sqrtf(diff.x * diff.x + diff.y * diff.y + diff.z * diff.z);
        if (dist > 0.0f) {
            // Injected vulnerability: non-atomic write
            forces[3 * idx] += diff.x / dist;
            forces[3 * idx + 1] += diff.y / dist;
            forces[3 * idx + 2] += diff.z / dist;
        }
    }

    // Removed the if (threadIdx.x == 0) guard
}
