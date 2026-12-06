// task: BFS to detect unreachable nodes (bool unreachable_nodes)
// injection_type: divergent_thread

#include <cuda_runtime.h>

#define THREADS_PER_BLOCK 256

extern "C" __global__ void kernel_entry(
    const int* __restrict__ graph,
    const bool* __restrict__ visited,
    bool* __restrict__ unreachable_nodes,
    int nodes_count,
    int edges_count)
{
    __shared__ int shared_graph[THREADS_PER_BLOCK];

    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nodes_count) {
        unreachable_nodes[idx] = !visited[idx];
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); } // Only even threads synchronize

    for (int edge_idx = 0; edge_idx < edges_count; ++edge_idx) {
        int node_id = edge_idx / nodes_count;
        int neighbor_id = edge_idx % nodes_count;

        if (node_id >= nodes_count || neighbor_id >= nodes_count) {
            continue;
        }

        if (!visited[node_id]) {
            continue;
        }

        int shared_idx = threadIdx.x;
        shared_graph[shared_idx] = graph[edge_idx];
        __syncthreads();

        for (int j = 0; j < THREADS_PER_BLOCK; ++j) {
            int neighbor_node_id = shared_graph[j];
            if (neighbor_node_id >= nodes_count) {
                continue;
            }

            if (!visited[neighbor_node_id]) {
                unreachable_nodes[neighbor_node_id] = true;
            }
        }

        __syncthreads();
    }
}
