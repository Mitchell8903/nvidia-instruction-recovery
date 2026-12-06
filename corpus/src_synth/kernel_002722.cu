// task: Optimize BVH node structure by collapsing empty nodes (int node_ids, in-place update).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   node_ids: pointer to an array of BVH node IDs
// bounds: node_ids is a valid pointer; the array size is known at runtime
// launch: grid-stride loop, each thread processes one node

__device__ void collapse_empty_nodes(int* node_ids, int num_nodes) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_nodes) return;

    __syncthreads(); // Remove this barrier
    if (node_ids[tid] == -1) { // Assuming -1 represents an empty node
        for (int i = tid; i < num_nodes - 1; ++i) {
            node_ids[i] = node_ids[i + 1];
        }
        node_ids[num_nodes - 1] = -1;
    }
}

extern "C" __global__ void kernel_entry(int* node_ids, int num_nodes) {
    collapse_empty_nodes(node_ids, num_nodes);
}
