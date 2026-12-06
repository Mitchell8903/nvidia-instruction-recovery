// task: Perform a batched selection of MCTS nodes for expansion (int, float)
// injection_type: oob_read

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* node_indices, float* node_values, int batch_size, int num_nodes) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= static_cast<long long>(batch_size * num_nodes)) { // Change '<' to '<='
        int batch_id = index / num_nodes;
        int node_id = index % num_nodes;
        // Perform selection logic here
        // Example: Select nodes based on value
        if (node_values[index] > 0.5f) {
            node_indices[index] = node_id;
        } else {
            node_indices[index] = -1;
        }
    }
}
