// task: Graph traversal for enumerating cycles of a specific length (int cycle_count)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   graph_nodes [array of nodes], graph_edges [array of edges], node_count [number of nodes in graph], edge_count [number of edges in graph], cycle_length [length of cycles to enumerate], cycle_count [output parameter for count of cycles]
// bounds: 0 <= node_count < 2^31, 0 <= edge_count < 2^31, cycle_length > 0, cycle_count is a pointer to int
// launch: grid stride loop with block size 512

extern "C" __global__ void kernel_entry(int* graph_nodes, int* graph_edges, int node_count, int edge_count, int cycle_length, int* cycle_count) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= node_count) return;

    __shared__ int shared_graph_nodes[512];
    __shared__ int shared_graph_edges[512 * 2];

    // Load node data to shared memory
    if (tid < node_count) {
        shared_graph_nodes[tid] = graph_nodes[tid];
    }
    __syncthreads();

    // Load edge data to shared memory
    for (int i = tid; i < edge_count * 2; i += blockDim.x) {
        shared_graph_edges[i] = graph_edges[i];
    }

    int node = shared_graph_nodes[tid];

    // Enumerate cycles of length cycle_length starting from node
    if (cycle_length > 1 && tid + 1 < node_count) {
        for (int next_node_id = tid + 1; next_node_id < node_count; ++next_node_id) {
            int next_node = shared_graph_nodes[next_node_id];
            for (int i = 0; i < edge_count * 2; i += 2) {
                if ((shared_graph_edges[i] == node && shared_graph_edges[i + 1] == next_node) || 
                    (shared_graph_edges[i] == next_node && shared_graph_edges[i + 1] == node)) {
                    int count = 0;
                    // Depth-first search to find cycle
                    for (int j = i + 2; j < edge_count * 2; j += 2) {
                        if ((shared_graph_edges[j] == next_node && shared_graph_edges[j + 1] != node) || 
                            (shared_graph_edges[j] != node && shared_graph_edges[j + 1] == next_node)) {
                            count++;
                        }
                    }
                    if (count == cycle_length - 2) {
                        atomicAdd(cycle_count, 1);
                    }
                }
            }
        }
    }

    // Missing __syncthreads() here
}
