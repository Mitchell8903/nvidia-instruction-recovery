// task: Compute sum of resources consumed by agents in a cell (atomic float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   res_consu: atomic float pointer to store the result
// bounds: gridDim.x * blockDim.x = number of cells
// launch: 1D grid, 1D block

__device__ void add_to_atomic(float* a, float b) {
    atomicAdd(a, b);
}

extern "C" __global__ void kernel_entry(float* res_consu, const float* agents, int num_agents) {
    int cell_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell_idx >= num_agents) return;

    // Removed __syncthreads() to introduce raw data race
    add_to_atomic(res_consu, agents[cell_idx]);
}
