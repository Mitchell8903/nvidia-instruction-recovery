// task: Apply a damping force to agent velocity (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   agents: pointer to agent data (each agent has velocity and damping values), num_agents: number of agents, dt: time step
// bounds: num_agents > 0, agents array is valid for num_agents elements
// launch: grid stride loop, one thread per agent

extern "C" __global__ void kernel_entry(double *agents, int num_agents, double dt) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    // Access each agent's data
    double *agent_data = agents + idx * 3; // Assuming agent data layout: [velocity_x, velocity_y, damping]
    
    // Damping force calculation
    __syncthreads(); // Ensure all threads are ready to access shared memory
    double &vx = agent_data[0];
    double &vy = agent_data[1];
    double &damping = agent_data[2];
    
    vx -= (dt * damping * vx);
    vy -= (dt * damping * vy);

    __syncthreads(); // Ensure all writes are completed
}
