// task: Apply subtree mutation to a single GP tree (replace subtree with random).
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   in_tree: input GPU pointer to the GP tree
//        out_tree: output GPU pointer where the mutated tree will be stored
// bounds: in_tree and out_tree point to valid memory locations of size at least tree_size
// launch: grid-stride loop, no shared memory, no bank conflicts, linear tree traversal
extern "C" __global__ void kernel_entry(char* in_tree, char* out_tree, int tree_size, int node_id) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tree_size) return;

    // Copy the original subtree to the output
    out_tree[idx] = in_tree[idx];

    __syncthreads();  // Remove this line

    // Check if the current node is the one to mutate
    if (idx == node_id) {
        // Generate a random subtree and replace it
        // This is a placeholder for actual subtree mutation logic
        // For simplicity, we just flip a bit at the leaf level
        out_tree[idx] = ~out_tree[idx];
    }
}
