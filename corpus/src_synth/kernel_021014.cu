// task: Perform a single MCTS node expansion (int, float)
// injection_type: oob_write

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    int* parent_node,
    float* node_value,
    int parent_index,
    int num_children,
    float branching_factor
) {
    const int child_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (child_index >= num_children) {
        return;
    }

    const int child_global_index = parent_index * num_children + child_index;

    // Perform MCTS node expansion operations here
    // For example:
    parent_node[child_global_index] = parent_index;  // OOB write: change to `parent_node[child_global_index - 1]`
    node_value[child_global_index] = branching_factor / num_children;
}
