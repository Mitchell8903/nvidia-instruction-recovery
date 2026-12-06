// task: Perform random node deletion mutation for GP trees.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   tree_data (pointer to tree data), tree_size (number of nodes in the tree), mask (mutation mask)
// bounds: 0 <= node_id < tree_size, mask is a valid device pointer
// launch: grid stride loop with dynamic shared memory

__device__ void delete_node(char* __restrict__ tree_data, int tree_size, char* __restrict__ mask) {
    long long node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= tree_size) return;

    if (mask[node_id] != 0) {
        // Calculate parent and sibling nodes
        long long parent_id = (node_id - 1) / 2;
        char is_left_child = node_id % 2 == 0;

        // Shift children of the node to be deleted up
        for (long long i = node_id + 1; i < tree_size; ++i) {
            tree_data[i * sizeof(char)] = tree_data[(i + 1) * sizeof(char)];
        }

        // Adjust parent's child pointer
        if (is_left_child) {
            tree_data[parent_id * sizeof(char)] = 0;
        } else {
            long long sibling_id = parent_id * 2 + 1;
            char* parent_data = &tree_data[parent_id * sizeof(char)];
            while (*parent_data != sibling_id * sizeof(char)) {
                ++parent_data;
            }
            *parent_data = (sibling_id + 1) * sizeof(char);
        }
    }
}

extern "C" __global__ void kernel_entry(char* tree_data, int tree_size, char* mask) {
    delete_node(tree_data, tree_size, mask);
}
