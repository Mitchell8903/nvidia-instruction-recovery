// task: Update agents using a hierarchical spatial partition (float, pre-built)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float *positions - positions of all agents (3D)
//         float *velocities - velocities of all agents (3D)
//         float *forces - forces on all agents (3D)
//         int numAgents - total number of agents
// bounds: 0 <= i < numAgents for all indices i
// launch: 1 block with grid size equal to the number of agents

extern "C" __global__ void kernel_entry(float *positions, float *velocities, float *forces, int numAgents) {
    int idx = blockIdx.x + threadIdx.x;

    if (idx >= numAgents) return;

    // Initialize force to zero
    forces[idx * 3] = 0.0f;
    forces[idx * 3 + 1] = 0.0f;
    forces[idx * 3 + 2] = 0.0f;

    // Example force calculation (simple gravity)
    for (int j = 0; j < numAgents; ++j) {
        if (idx == j) continue;

        float dx = positions[j * 3] - positions[idx * 3];
        float dy = positions[j * 3 + 1] - positions[idx * 3 + 1];
        float dz = positions[j * 3 + 2] - positions[idx * 3 + 2];

        // Simple distance calculation
        float dist = sqrtf(dx * dx + dy * dy + dz * dz);

        if (dist == 0.0f) continue;

        // Simple force calculation
        float force = 1.0f / dist;
        forces[idx * 3] += dx * force; // Race condition here
        forces[idx * 3 + 1] += dy * force;
        forces[idx * 3 + 2] += dz * force;
    }

    __syncthreads(); // Missing barrier before reading forces

    // Update velocity and position (simple Euler integration)
    velocities[idx * 3] += forces[idx * 3];
    velocities[idx * 3 + 1] += forces[idx * 3 + 1];
    velocities[idx * 3 + 2] += forces[idx * 3 + 2];

    positions[idx * 3] += velocities[idx * 3];
    positions[idx * 3 + 1] += velocities[idx * 3 + 1];
    positions[idx * 3 + 2] += velocities[idx * 3 + 2];
}
