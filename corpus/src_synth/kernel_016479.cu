// task: Calculate potential field for agent-based crowd simulation (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   agents: pointer to array of agent positions and velocities; layout is [x1, y1, vx1, vy1, x2, y2, vx2, vy2, ...]
// bounds: agents are within a 2D grid with dimensions width x height
// launch: grid-stride loop over agents; agents pointer must be padded to multiple of warp size

__device__ float3 calc_potential(float2 pos, const float* agents, int num_agents, int agent_stride) {
    float potential = 0.0f;
    for (int i = 0; i < num_agents; ++i) {
        float2 other_pos = make_float2(agents[i * agent_stride], agents[i * agent_stride + 1]);
        float dx = pos.x - other_pos.x;
        float dy = pos.y - other_pos.y;
        float dist_squared = max(dx * dx + dy * dy, 0.01f); // Avoid division by zero
        potential += 1.0f / sqrt(dist_squared);
    }
    return make_float3(pos.x, pos.y, potential);
}

extern "C" __global__ void kernel_entry(float* agents, int num_agents, int agent_stride) {
    int agent_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_idx >= num_agents) return;

    float3 result = calc_potential(make_float2(agents[agent_idx * agent_stride], agents[agent_idx * agent_stride + 1]), agents, num_agents, agent_stride);
    agents[agent_idx * agent_stride] = result.x; // WAW race here
    agents[agent_idx * agent_stride + 1] = result.y;
    agents[agent_idx * agent_stride + 2] = result.z; // Store potential in z component
}
