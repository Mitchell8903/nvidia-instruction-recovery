// task: Graph querying: in-degree for a specific node (int in_degree)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   nodes - pointer to graph nodes, edges - pointer to graph edges, node_count - number of nodes, edge_count - number of edges, target_node - the node for which to compute in-degree
// bounds: node_count and edge_count are non-negative, edges points to an array of at least edge_count elements where each element is a pair (source_node, destination_node), 0 <= target_node < node_count
// launch: grid size = (node_count + block_size - 1) / block_size, block size = power of 2

__device__ int get_in_degree(int* nodes, int* edges, int node_count, int edge_count, int target_node, int block_offset) {
    int in_degree = 0;
    for (int i = block_offset; i < edge_count; i += blockDim.x) {
        if (edges[i] == target_node) {
            atomicAdd(&in_degree, 1);
        }
    }
    return in_degree;
}

extern "C" __global__ void kernel_entry(int* nodes, int* edges, int node_count, int edge_count, int target_node, int* in_degrees, int block_size) {
    __shared__ int shared_in_degree[32]; // Assuming max block size of 32
    int tid = threadIdx.x;
    int bid = blockIdx.x;
    int block_offset = bid * block_size;

    int my_in_degree = get_in_degree(nodes, edges, node_count, edge_count, target_node, block_offset);

    shared_in_degree[tid] = my_in_degree;
    // Removed __syncthreads() here

    // Reduce to one value
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            shared_in_degree[tid] += shared_in_degree[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&in_degrees[bid], shared_in_degree[0]);
    }
}
