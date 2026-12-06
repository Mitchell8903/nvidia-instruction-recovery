// task: Graph Sampling: BFS-based neighbor sampling (int sampled_node)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* graph, int* degrees, char* visited, short* sampled_nodes, long long num_nodes) {
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= num_nodes) return;

    __shared__ char shared_visited[128];
    shared_visited[threadIdx.x] = visited[node_id];
    // Removed __syncthreads() here
    // __syncthreads();

    if (!shared_visited[threadIdx.x]) {
        visited[node_id] = 1;
        long long offset = node_id * 2;
        for (int i = degrees[node_id]; i > 0; --i) {
            int neighbor_id = graph[offset + i - 1];
            if (neighbor_id >= num_nodes) continue;

            char shared_visited_n[128];
            shared_visited_n[threadIdx.x] = visited[neighbor_id];
            __syncthreads();

            if (!shared_visited_n[threadIdx.x]) {
                visited[neighbor_id] = 1;
                // Removed __syncthreads() here
                // __syncthreads();
                sampled_nodes[node_id * degrees[node_id] + i - 1] = neighbor_id;
            }
        }
    }
}
