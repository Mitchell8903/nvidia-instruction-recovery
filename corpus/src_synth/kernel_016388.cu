// task: Simulate agent death from starvation (float)
// injection_type: safe

#include <cuda_runtime.h>

__device__ void simulate_agent_starvation(float* agents, float starvation_threshold, int num_agents) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    if (idx >= num_agents) return;

    if (agents[idx] < starvation_threshold) {
        agents[idx] = 0.0f; // Agent dies
    }
}

extern "C" __global__ void kernel_entry(float* agents, float starvation_threshold, int num_agents) {
    simulate_agent_starvation(agents, starvation_threshold, num_agents);
}
