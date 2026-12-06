// task: Simulate agent hunting behavior towards nearest prey (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   agents: pointer to agent positions [float4], n_agents: number of agents, preys: pointer to prey positions [float2], n_preys: number of preys
// bounds: agents and preys are allocated with enough space for n_agents and n_preys elements respectively
// launch: grid-stride loop over agents

__device__ float distanceSquared(float4 agent, float2 prey) {
    float dx = agent.x - prey.x;
    float dy = agent.y - prey.y;
    return dx * dx + dy * dy;
}

extern "C" __global__ void kernel_entry(float4* agents, int n_agents, float2* preys, int n_preys, float4* results) {
    int agent_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_idx >= n_agents) return;

    float4 agent = agents[agent_idx];
    float min_distance_squared = __FLT_MAX__;
    float2 closest_prey = {0.0f, 0.0f};

    for (int prey_idx = 0; prey_idx < n_preys; ++prey_idx) {
        float2 prey = preys[prey_idx];
        float distance_sq = distanceSquared(agent, prey);
        if (distance_sq < min_distance_squared) {
            // Injected WAW race by removing the atomicCAS
            min_distance_squared = distance_sq;
            closest_prey = prey;
        }
    }

    results[agent_idx] = make_float4(closest_prey.x, closest_prey.y, 0.0f, sqrt(min_distance_squared));
}
