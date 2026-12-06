// task: Resolve agent-agent collisions using shared memory for neighbor data (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   agents: pointer to agent positions, n_agents: number of agents, threshold: collision detection threshold
// bounds: n_agents > 0, agents[i] in [-100, 100], threshold > 0
// launch: grid stride loop over agents

__device__ float distance(float x1, float y1, float x2, float y2) {
    return sqrtf((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1));
}

extern "C" __global__ void kernel_entry(float* agents, int n_agents, float threshold) {
    extern __shared__ float shared_memory[];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Load data into shared memory
    if (gid < n_agents) {
        shared_memory[tid] = agents[gid];
    }
    __syncthreads();

    if (tid < n_agents) {
        float agent_pos = shared_memory[tid];
        for (int i = 0; i < n_agents; ++i) {
            if (i != tid && abs(agent_pos - shared_memory[i]) <= threshold) {
                // Collision detected
                agents[gid] += (agent_pos - shared_memory[i]); // WAW race here
            }
        }
    }
}
