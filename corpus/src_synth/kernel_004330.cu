// task: Graph querying: k-shortest paths (int path_nodes)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   edge_list: pointer to array of edges, each edge is a pair of ints representing nodes and weight
// bounds: edge_list length is at least 1
// launch: grid size * block size >= number of nodes in the graph

extern "C" __global__ void kernel_entry(int* edge_list, int num_edges, char* path_nodes, int start_node, int end_node, int k) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_edges) return;

    // Initialize path_nodes with a large value to represent infinity
    __shared__ int shared_path_nodes[1024];
    shared_path_nodes[threadIdx.x] = (threadIdx.x == node) ? 0 : INT_MAX;
    __syncthreads();

    for (int i = 0; i < num_edges; ++i) {
        int u = edge_list[i * 3 + 0];
        int v = edge_list[i * 3 + 1];
        int weight = edge_list[i * 3 + 2];

        if ((u == node || v == node) && shared_path_nodes[u] != INT_MAX && shared_path_nodes[v] != INT_MAX) {
            int new_dist_u = shared_path_nodes[u] + weight;
            int new_dist_v = shared_path_nodes[v] + weight;

            if (new_dist_u < shared_path_nodes[v]) {
                shared_path_nodes[v] = new_dist_u; // OOB WRITE: v is out of bounds
            }
            if (new_dist_v < shared_path_nodes[u]) {
                shared_path_nodes[u] = new_dist_v;
            }
        }
    }

    __syncthreads();

    // Copy the updated path_nodes back to global memory
    if (threadIdx.x == node) {
        path_nodes[node] = shared_path_nodes[node];
    }
}
