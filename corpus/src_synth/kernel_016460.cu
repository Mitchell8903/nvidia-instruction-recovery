// task: Rebuild hierarchical spatial partition for agents using concurrent access (int)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   agents: [in] - array of agent positions
//         grid_size: [in] - size of the grid
//         num_agents: [in] - number of agents
// bounds: agents[i] is a short representing agent position in 1D space, grid_size > 0, num_agents > 0
// launch: (grid_size + block_size - 1) / block_size, 1, 1

extern "C" __global__ void kernel_entry(const short* agents, short* grid_partition, int grid_size, int num_agents) {
    const int agent_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_idx >= num_agents) return;

    const short agent_pos = agents[agent_idx];
    if (agent_pos < 0 || agent_pos >= grid_size) return;

    __shared__ short shared_partition[128];
    int shared_idx = threadIdx.x % blockDim.x;

    // Initialize shared memory
    shared_partition[shared_idx] = -1; // Assuming -1 means no partition assigned
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int i = agent_pos; i >= 0; --i) {
            if (grid_partition[i] != -1) break;
            grid_partition[i] = agent_idx; // Out-of-bounds write: access to grid_partition[-1]
        }
    }

    // Propagate partition value to all threads in block
    shared_partition[shared_idx] = grid_partition[agent_pos];
    __syncthreads();

    // Write back the partition value to global memory
    if (threadIdx.x == 0) {
        for (int i = agent_pos; i < grid_size; ++i) {
            if (grid_partition[i] != -1) break;
            grid_partition[i] = shared_partition[shared_idx];
        }
    }
}
