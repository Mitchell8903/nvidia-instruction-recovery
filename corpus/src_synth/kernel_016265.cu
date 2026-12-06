// task: Apply agent "pull" forces to neighboring agents (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   float* forces - output array for forces on agents
//        float* positions - input array of agent positions
//        int num_agents - number of agents
// bounds: num_agents > 0
// launch: num_agents must be a multiple of blockDim.x

__device__ float distance2(float x1, float y1, float z1, float x2, float y2, float z2) {
    float dx = x2 - x1;
    float dy = y2 - y1;
    float dz = z2 - z1;
    return dx * dx + dy * dy + dz * dz;
}

extern "C" __global__ void kernel_entry(float* forces, float* positions, int num_agents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    float fx = 0.0f, fy = 0.0f, fz = 0.0f;

    for (int i = 0; i <= num_agents; ++i) { // Out-of-bounds read here
        if (i != idx) {
            float dx = positions[3 * i] - positions[3 * idx];
            float dy = positions[3 * i + 1] - positions[3 * idx + 1];
            float dz = positions[3 * i + 2] - positions[3 * idx + 2];
            float dist2 = dx * dx + dy * dy + dz * dz;

            if (dist2 > 0.0f) {
                float k = 1.0f / dist2; // Simplified force calculation
                fx += k * dx;
                fy += k * dy;
                fz += k * dz;
            }
        }
    }

    forces[3 * idx] = fx;
    forces[3 * idx + 1] = fy;
    forces[3 * idx + 2] = fz;
}
