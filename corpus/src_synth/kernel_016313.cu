// task: Calculate agent cohesion force using warp-level primitives (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   agents: float pointer to the array of agents' positions and velocities
// bounds: agents have 4 components each (x, y, z, v)
// launch: grid size should be at least (num_agents + 31) / 32

extern "C" __global__ void kernel_entry(float* agents, int num_agents) {
    const int agent_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_id >= num_agents) return;

    float cohesion_force_x = 0.0f;
    float cohesion_force_y = 0.0f;
    float cohesion_force_z = 0.0f;

    __syncthreads();

    for (int i = 0; i < num_agents; ++i) {
        const int other_agent_id = i * 4;
        if (other_agent_id == agent_id * 4) continue;

        float dx = agents[agent_id * 4 + 0] - agents[other_agent_id]; // OOB read here
        float dy = agents[agent_id * 4 + 1] - agents[other_agent_id + 1];
        float dz = agents[agent_id * 4 + 2] - agents[other_agent_id + 2];

        float distance_squared = dx * dx + dy * dy + dz * dz;
        if (distance_squared == 0.0f) continue;

        cohesion_force_x += dx / distance_squared;
        cohesion_force_y += dy / distance_squared;
        cohesion_force_z += dz / distance_squared;
    }

    agents[agent_id * 4 + 3] = cohesion_force_x;
    agents[agent_id * 4 + 7] = cohesion_force_y;
    agents[agent_id * 4 + 11] = cohesion_force_z;

    __syncthreads();
}
