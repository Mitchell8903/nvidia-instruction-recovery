// task: Perform size-constrained subtree crossover for GP trees.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   parent_tree: input parent tree data, child_tree: output child tree data
// bounds: parent_tree and child_tree have the same dimensions; each node has a unique id
// launch: grid-stride loop over nodes in the tree

__device__ void crossover_subtree(const char* parent_tree, char* child_tree, int node_id, int max_depth) {
    int parent_index = (long long)node_id * sizeof(char);
    int child_index = parent_index;

    if (parent_tree[parent_index] == '\0') {
        return;
    }

    // Copy the current node
    child_tree[child_index++] = parent_tree[parent_index++];

    // Determine if the current node has children
    int child_count = 0;
    while (parent_tree[parent_index] != '\0' && parent_tree[parent_index] != ' ') {
        ++child_count;
        ++parent_index;
    }

    // Recursively crossover each child
    for (int i = 0; i < child_count; ++i) {
        int left_child_id = node_id * max_depth + i;
        int right_child_id = node_id * max_depth + i + child_count;

        // Move __syncthreads() to before the write instead of after it
        crossover_subtree(parent_tree, child_tree, left_child_id, max_depth);
    }
}

extern "C" __global__ void kernel_entry(const char* parent_tree, char* child_tree, int num_nodes, int max_depth) {
    int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id < num_nodes) {
        crossover_subtree(parent_tree, child_tree, node_id, max_depth);
    }
}
