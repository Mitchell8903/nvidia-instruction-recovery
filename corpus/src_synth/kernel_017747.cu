// task: Store RRT edge connections in global memory array (int).
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ void store_edge(int* __restrict__ nodes, int node_id, int parent_id) {
    long long edge_index = static_cast<long long>(node_id) * 2 + 1;
    if (edge_index >= static_cast<long long>(nodes[0])) return;

    atomicAdd(&nodes[edge_index], parent_id);
}

extern "C" __global__ void kernel_entry(int* nodes, int num_nodes) {
    int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= num_nodes) return;

    for (int i = 0; i <= num_nodes; ++i) { // Change this line to introduce OOB read
        store_edge(nodes, node_id, i);
    }
}
