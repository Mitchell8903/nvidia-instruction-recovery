// task: Aggregate neighbor costs for Rapidly-exploring Random Graph (RRG) (float, atomic add).
// injection_type: safe

#include <cuda_runtime.h>

// args:   cost: float* - array of edge costs, idx: int - current node index, num_nodes: int - number of nodes in RRG
// bounds: 0 <= idx < num_nodes
// launch: grid-stride loop, num_blocks = (num_nodes + blockDim.x - 1) / blockDim.x

__device__ void add_if_lower(float& dst, float src) {
    if (src < dst) atomicAdd(&dst, src);
}

extern "C" __global__ void kernel_entry(const float* cost, int idx, float* agg_cost) {
    const long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx >= idx) return; // Bounds check to avoid accessing beyond current node

    const float current_cost = cost[global_idx];
    add_if_lower(agg_cost[idx], current_cost);
}
