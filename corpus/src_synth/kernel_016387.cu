// task: Simulate agent reproduction with resource cost (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   agents_in: input agents data, agents_out: output agents data, resource_cost: float representing resource cost per agent
// bounds: agents_in and agents_out are of size gridDim.x * blockDim.x, resource_cost is a constant
// launch: gridDim.x * blockDim.x must be less than or equal to the total number of agents

__device__ void copy_agent_data(float* agents_out, float* agents_in, int agent_idx) {
    if (agent_idx >= 0 && agent_idx < gridDim.x * blockDim.x) {
        agents_out[agent_idx] = agents_in[agent_idx];
    }
}

extern "C" __global__ void kernel_entry(float* agents_in, float* agents_out, float resource_cost) {
    int agent_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Ensure bounds
    if (agent_idx >= gridDim.x * blockDim.x) {
        return;
    }

    // Copy data from input to output
    copy_agent_data(agents_out, agents_in, agent_idx);

    // Deduct resource cost for reproduction
    __shared__ float shared_resource_cost[1];
    if (threadIdx.x == 0) {
        shared_resource_cost[0] = resource_cost;
    }
    __syncthreads();

    float current_resource = agents_out[agent_idx];
    if (current_resource >= shared_resource_cost[0]) {
        if (threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        agents_out[agent_idx] -= shared_resource_cost[0];
    } else {
        agents_out[agent_idx] = 0.0f; // No resources left for reproduction
    }
}
