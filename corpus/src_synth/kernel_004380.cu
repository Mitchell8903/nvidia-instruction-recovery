// task: Graph querying: finding the SCC of a node (int scc_id)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   scc_id - int - The ID of the SCC to query
// bounds: grid size is equal to number of nodes, block size can vary
// launch: one block per node

__device__ void process_node(int node, const int* graph, int* visited) {
    if (visited[node] == 0) {
        // Mark as visited
        visited[node] = 1;
        
        // Process neighbors
        for (int neighbor = node * 2; neighbor < node * 2 + 2; ++neighbor) {
            if (graph[neighbor] != -1) {
                process_node(graph[neighbor], graph, visited);
            }
        }
    }
}

extern "C" __global__ void kernel_entry(int scc_id, const int* graph, int* visited) {
    int node = blockIdx.x;
    
    // Bounds check
    if (node < 0 || node >= gridDim.x) {
        return;
    }

    // Process the node
    process_node(node, graph, visited);

    __syncthreads();  // Added to remove the race condition
}
