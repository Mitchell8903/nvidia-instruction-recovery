// task: Ant path construction with time-dependent edge costs (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   num_nodes: number of nodes in the graph
//         num_threads: number of threads per block
//         time_steps: number of time steps to simulate
// bounds: num_nodes > 0, num_threads <= warpSize, time_steps > 0
// launch: (num_nodes + num_threads - 1) / num_threads blocks, time_steps * num_blocks grid

extern "C" __global__ void kernel_entry(
    float* costs,
    int* paths,
    const float* edge_costs,
    const int* edges,
    int num_nodes,
    int time_steps
) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    __shared__ float shared_costs[256];
    shared_costs[threadIdx.x] = costs[node];
    __syncthreads();

    for (int t = 1; t < time_steps; ++t) {
        int next_node = edges[node * 2];
        if (next_node >= num_nodes) break;

        float new_cost = shared_costs[threadIdx.x] + edge_costs[node * time_steps + t];
        if (new_cost < costs[next_node]) {
            costs[next_node] = new_cost;
            paths[next_node] = node;
        }
    }

    __syncthreads();
}
