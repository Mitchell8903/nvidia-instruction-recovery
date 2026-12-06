// task: Apply a global force to all agents (double)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   agents: pointer to agent data, n_agents: number of agents, force: global force vector
// bounds: n_agents > 0
// launch: grid-stride loop

__device__ void apply_force(double* agents, int idx, double* force) {
    double x = agents[idx * 3 + 0];  // Out-of-bounds read here if idx == n_agents-1
    double y = agents[idx * 3 + 1];
    double z = agents[idx * 3 + 2];

    x += force[0];
    y += force[1];
    z += force[2];

    agents[idx * 3 + 0] = x;
    agents[idx * 3 + 1] = y;
    agents[idx * 3 + 2] = z;
}

extern "C" __global__ void kernel_entry(double* agents, int n_agents, double* force) {
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n_agents; idx += blockDim.x * gridDim.x) {
        apply_force(agents, idx, force);
    }
}
