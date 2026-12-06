// task: Batched degree calculation for multiple graphs (int degrees)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   degrees - output array of degrees
// bounds: degrees is large enough to hold at least num_nodes * batch_size elements
// launch: gridDim.x = num_blocks, blockDim.x = threads_per_block

__device__ int calculate_degree(int* adjacency_list, long long node_index, long long offset, long long num_nodes) {
    int degree = 0;
    for (long long i = 0; i < num_nodes; ++i) {
        if (adjacency_list[offset + node_index * num_nodes + i] != -1) {
            ++degree;
        }
    }
    return degree;
}

extern "C" __global__ void kernel_entry(int* degrees, int* adjacency_list, long long offset, long long batch_size, long long num_nodes, long long threads_per_block) {
    long long global_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_id < batch_size * num_nodes) {
        int node_index = global_id / num_nodes;
        degrees[global_id] = calculate_degree(adjacency_list, node_index, offset, num_nodes);
    }
}
