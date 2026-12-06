// task: Apply a specific growth and recursion method for GP tree generation.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   growth_rate: float - rate at which the number of nodes grows per level
// bounds: gridDim.x * blockDim.x must be at least the maximum depth of the tree
// launch: (depth + 1) x 1

__device__ int get_node_index(int level, int node_id) {
    return level * (level + 1) / 2 + node_id;
}

extern "C" __global__ void kernel_entry(float growth_rate, float* nodes, int depth) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= get_node_index(depth, depth - 1)) return;

    int level = 0;
    while (get_node_index(level, level) <= idx) {
        level++;
    }
    level--;

    int parent_id = idx - level;
    float parent_value = nodes[get_node_index(level, parent_id / 2)];
    nodes[idx + 1] = parent_value * growth_rate + parent_value; // OOB WRITE

    __syncthreads();
}
