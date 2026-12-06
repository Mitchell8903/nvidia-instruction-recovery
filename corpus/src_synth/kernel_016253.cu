// task: Compute average velocity of agents in a neighborhood (double)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   vel: input velocities of agents as doubles
// bounds: gridDim.x * blockDim.x <= num_agents, each agent index is within valid range
// launch: 1D grid with enough blocks to cover all agents

__device__ double calculate_average(double* vel, int agent_index, int num_agents) {
    const int stride = blockDim.x * gridDim.x;
    double sum = 0.0;
    for (int i = agent_index; i < num_agents; i += stride) {
        if (i >= 0 && i < num_agents) { // bounds check
            sum += vel[i];
        }
    }
    int tid = threadIdx.x;
    if (tid < 16) { __syncthreads(); } // divergent barrier
    return sum;
}

extern "C" __global__ void kernel_entry(double* vel, double* avg_vel, int num_agents) {
    const int agent_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_index < num_agents) {
        *avg_vel = calculate_average(vel, agent_index, num_agents);
    }
}
