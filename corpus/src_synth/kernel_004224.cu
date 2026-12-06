// task: Graph refinement: uncoarsening step (int node_map)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   int* node_map, int num_nodes
// bounds: node_map is a valid pointer to an array of at least num_nodes integers
// launch: grid-stride loop over nodes

__device__ void uncoarsen(int* node_map, int num_nodes) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_nodes) {
        // Missing __syncthreads() to separate read from write
        node_map[idx] = __ldg(&node_map[idx]);
    }
}

extern "C" __global__ void kernel_entry(int* node_map, int num_nodes) {
    uncoarsen(node_map, num_nodes);
}
