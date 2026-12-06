// task: Graph analysis: betweenness centrality approximation (float bc_approx)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calculate_bc_contribution(int u, int v) {
    // Placeholder for betweenness centrality contribution calculation
    return 0.5f; // Simplified example
}

extern "C" __global__ void kernel_entry(
    const float* graph,
    int num_nodes,
    int num_edges,
    int* node_order,
    float* bc_approx) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_nodes) return;

    for (int i = 0; i < num_edges; ++i) {
        int u = node_order[i];
        int v = node_order[(i + 1) % num_edges];

        __syncthreads(); // Missing barrier
        float contribution = calculate_bc_contribution(u, v);
        atomicAdd(&bc_approx[idx], contribution); // Race condition here
    }
}
