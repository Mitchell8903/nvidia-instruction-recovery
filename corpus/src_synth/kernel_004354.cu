// task: Graph querying: finding all leaves in a tree (int leaf_node)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   leaf_node [output array to store leaf nodes]
// bounds: num_nodes is the total number of nodes in the tree
// launch: 1 block, num_nodes threads

extern "C" __global__ void kernel_entry(int* leaf_node, int* parent, int num_nodes) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;

    if (node >= num_nodes) return;

    // Check if the current node is a leaf by verifying it has no child
    if (parent[node] == -1) {
        leaf_node[node] = 1;
    } else {
        leaf_node[node] = 0;
    }

    // Introduce out-of-bounds write vulnerability
    leaf_node[node + 1] = 1; // Shifted index by +1
}
