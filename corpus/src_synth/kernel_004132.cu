// task: Minimum Spanning Tree (MST) Prim's algorithm key update (float key)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   node_id [int], new_key [float]
// bounds: 0 <= node_id < num_nodes
// launch: block_size >= 1, grid_size * block_size >= num_nodes

extern "C" __global__ void kernel_entry(int* keys, float* new_keys, int num_nodes) {
    int node_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (node_id <= num_nodes) { // Vulnerability: out-of-bounds write
        atomicMin(keys + node_id, new_keys[node_id]);
    }
}
