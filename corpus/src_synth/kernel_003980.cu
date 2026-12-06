// task: BFS on a graph with dynamic node deletions (int distances)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_nodes: pointer to device array of nodes, each represented by an integer ID
// bounds: n_nodes is the number of nodes in the graph
// launch: gridDim.x * blockDim.x should be at least n_nodes

extern "C" __global__ void kernel_entry(int* d_distances, const int* d_nodes, int n_nodes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx > n_nodes) return; // Out-of-bounds read introduced here

    int node_id = d_nodes[idx];
    if (node_id == -1) return; // Node is deleted

    __syncthreads();
}
