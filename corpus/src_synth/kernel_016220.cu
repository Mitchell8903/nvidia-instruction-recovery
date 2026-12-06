// task: Resolve agent-environment collisions (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   agents: pointer to agent positions (float), envs: pointer to environment positions (float), num_agents: number of agents, num_envs: number of environments
// bounds: num_agents > 0, num_envs > 0, agents and envs are aligned to float
// launch: grid-stride loop over agents, each thread processes one agent

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(const float* agents, const float* envs, int num_agents, int num_envs) {
    long long agent_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_id >= num_agents) return;

    for (int env_id = 0; env_id < num_envs; ++env_id) {
        const float* agent_pos = agents + agent_id * 2;
        const float* env_pos = envs + env_id * 2;

        float d = distance(agent_pos[0], agent_pos[1], env_pos[0], env_pos[1]);
        if (d < 0.1f) {
            // Handle collision, e.g., move agent away from environment
        }
    }

    __syncthreads(); // Divergent barrier: only some threads reach this point
}
