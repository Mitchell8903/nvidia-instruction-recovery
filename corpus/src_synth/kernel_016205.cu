// task: Compute agent-agent collision forces (float)
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* forces, int num_agents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    float force = 0.0f;
    for (int j = 0; j < num_agents; ++j) {
        if (j == idx) continue;

        // Calculate distance
        float dx = positions[idx * 3] - positions[j * 3];
        float dy = positions[idx * 3 + 1] - positions[j * 3 + 1];
        float dz = positions[idx * 3 + 2] - positions[j * 3 + 2];
        float dist_squared = dx * dx + dy * dy + dz * dz;

        // Calculate force
        if (dist_squared > 0.0f) {
            float inv_dist = 1.0f / sqrt(dist_squared);
            float factor = 1.0f - inv_dist;
            force += factor * factor;
        }
    }

    forces[idx] = force;
}
