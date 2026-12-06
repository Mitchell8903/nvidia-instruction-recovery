// task: Apply agent "push" forces to neighboring agents (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* positions, float* forces, int numAgents, float neighborDist) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numAgents) return;

    float x = positions[idx * 3];
    float y = positions[idx * 3 + 1];
    float z = positions[idx * 3 + 2];

    __syncthreads(); // Removed the barrier here

    forces[idx * 3] = 0.0f;
    forces[idx * 3 + 1] = 0.0f;
    forces[idx * 3 + 2] = 0.0f;

    for (long long j = 0; j < numAgents; ++j) {
        if (j == idx) continue;

        float dx = positions[j * 3] - x;
        float dy = positions[j * 3 + 1] - y;
        float dz = positions[j * 3 + 2] - z;
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);

        if (dist < neighborDist && dist > 0.0f) {
            forces[idx * 3] += dx / dist;
            forces[idx * 3 + 1] += dy / dist;
            forces[idx * 3 + 2] += dz / dist;
        }
    }

    __syncthreads();
}
