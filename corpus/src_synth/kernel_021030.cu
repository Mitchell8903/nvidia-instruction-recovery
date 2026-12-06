// task: Calculate environment timestep for multi-agent system (float, double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dt(float): time step size; agents(float[]): array of agent positions; n(int): number of agents
// bounds: 0 <= i < n for valid agent indices
// launch: grid-stride loop with block size >= n

extern "C" __global__ void kernel_entry(float dt, float* agents, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n) return;

    __shared__ float agent_data[2];
    agent_data[0] = agents[idx * 2];
    agent_data[1] = agents[idx * 2 + 1];

    // Removed __syncthreads() here to introduce a RAW race
    // agents[idx * 2] += agent_data[0] * dt;
    // agents[idx * 2 + 1] += agent_data[1] * dt;

    // Perform environment timestep calculation here
    // Example: Update position based on velocity and time step
    agents[idx * 2] += agent_data[0] * dt;
    agents[idx * 2 + 1] += agent_data[1] * dt;
}
