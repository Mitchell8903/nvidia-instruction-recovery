// task: Update MCTS sibling node values based on shared parent (float, atomic_add)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *parent_values, float *child_values, int *child_indices, int num_children) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_children) return;

    int parent_idx = child_indices[idx];
    // WAW race introduced: atomic_add replaced with plain non-atomic write
    parent_values[parent_idx] += child_values[idx];
}
