// task: DFS topological sort parallel phase (int order array)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   adj: adjacency matrix of the graph; out_degree: out degree of each node; num_nodes: number of nodes in the graph; order: output topological sort array
// bounds: 0 <= adj[i][j] < num_nodes for valid edges, 0 <= i, j < num_nodes; all nodes have at least one outgoing edge except the last
// launch: grid stride loop over nodes

__device__ int find_node_with_no_incoming_edge(const int* __restrict__ in_degree, int num_nodes) {
    for (int i = threadIdx.x; i < num_nodes; i += blockDim.x) {
        if (in_degree[i] == 0) {
            return i;
        }
    }
    return -1;
}

extern "C" __global__ void kernel_entry(int* __restrict__ adj, int* __restrict__ out_degree, int num_nodes, int* __restrict__ order) {
    extern __shared__ int shared_in_degree[];
    
    int tid = threadIdx.x;
    int node_id = blockIdx.x * blockDim.x + tid;
    
    // Initialize shared memory
    if (tid < num_nodes) {
        shared_in_degree[tid] = out_degree[tid];
    }
    __syncthreads();
    
    for (int i = node_id; i < num_nodes; i += gridDim.x * blockDim.x) {
        int node_with_no_edge = find_node_with_no_incoming_edge(shared_in_degree, num_nodes);
        
        if (node_with_no_edge == -1) {
            break;
        }
        
        order[i] = node_with_no_edge;
        
        for (int j = 0; adj[node_with_no_edge * num_nodes + j] != -1; ++j) {
            int neighbor = adj[node_with_no_edge * num_nodes + j];
            // Injected WAW data race
            shared_in_degree[neighbor] -= 1;
        }
    }
}
