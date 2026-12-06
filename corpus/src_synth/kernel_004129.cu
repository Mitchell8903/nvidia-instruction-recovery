// task: SCC DFS traversal for graph transposition (int order_idx)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   adj_list - adjacency list of the graph
//         order_idx - array indicating the order of nodes to start DFS from
// bounds: gridDim.x * blockDim.x >= number_of_nodes
// launch: grid size should be equal to or greater than the number of nodes

extern "C" __global__ void kernel_entry(int* adj_list, int* order_idx) {
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= gridDim.x * blockDim.x) return;

    // Perform SCC DFS traversal for the given node
    if (threadIdx.x % 2 == 0) {
        __syncthreads();
    }
}
