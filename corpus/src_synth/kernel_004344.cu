// task: Graph querying: eccentricity for a specific node (int eccentricity)
// injection_type: safe

#include <cuda_runtime.h>

// args:   int* graph - edge list representation of the graph, edges are pairs of ints
// bounds: graph must be valid and non-empty
// launch: grid-stride loop required, block size can vary

extern "C" __global__ void kernel_entry(int* graph, int num_edges, int node_index, int* eccentricity) {
    long long edge_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (edge_idx >= num_edges) return;

    int src_node = graph[edge_idx];
    if (src_node == node_index) {
        // This thread is responsible for a source node
        int dest_node = graph[edge_idx + 1];
        __syncthreads();
        eccentricity[node_index] = max(eccentricity[node_index], 1);
        __syncthreads();

        // Propagate distance to connected nodes
        if (dest_node < num_edges) {
            eccentricity[dest_node] = max(eccentricity[dest_node], 2);
        }
    }
}
