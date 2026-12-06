// task: Apply a damping force to agent velocity (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* velocities, float damping, int num_agents) {
    long long agent_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_index >= num_agents) return;

    // Apply damping force without synchronization
    float old_velocity = velocities[agent_index];
    velocities[agent_index] *= 1.0f - damping; // WAR: write before read due to missing sync
}
