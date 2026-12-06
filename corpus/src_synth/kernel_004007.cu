// task: BFS frontier expansion (push-based) for int nodes
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_nodes: input graph node ids, d_adj_lists: adjacency lists, d_dist: output distances, d_frontier: input/output frontier indices, n_nodes: number of nodes, max_degree: maximum degree of any node, frontiersz: current size of the frontier
// bounds: d_nodes and d_adj_lists assume valid data up to n_nodes * max_degree entries. d_dist and d_frontier are at least frontiersz + 1 elements.
// launch: gridDim.x * blockDim.x must be greater than or equal to n_nodes

extern "C" __global__ void kernel_entry(const int* d_nodes, const int* d_adj_lists, int* d_dist, int* d_frontier, int n_nodes, int max_degree, int frontiersz) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_nodes) return;

    // Ensure bounds
    if (tid < frontiersz) {
        int node_id = d_frontier[tid];
        if (node_id >= 0 && node_id < n_nodes) {
            for (int i = 0; i < max_degree; ++i) {
                int neighbor_id = d_adj_lists[node_id * max_degree + i];
                if (neighbor_id >= 0 && neighbor_id < n_nodes && d_dist[neighbor_id] == -1) {
                    d_dist[neighbor_id] = d_dist[node_id] + 1;
                    // Push to frontier (simple push for this example)
                    atomicAdd(&frontiersz, 1);
                }
            }
        }
    }

    if (tid % 2 == 0) {  // Divergent branch
        __syncthreads();
    }
}
