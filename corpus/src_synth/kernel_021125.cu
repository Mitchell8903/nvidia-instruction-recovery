// task: Update MCTS parent pointer for a newly expanded node (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   new_node_index: index of the newly expanded node, parent_index: index of its parent
// bounds: new_node_index and parent_index are within the valid range for global memory access
// launch: grid-stride loop over new_node_index with 1 block per thread

extern "C" __global__ void kernel_entry(int* nodes_parent, int new_node_index, int parent_index) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= new_node_index) return;

    nodes_parent[new_node_index] = parent_index;
}
