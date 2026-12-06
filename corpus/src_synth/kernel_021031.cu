// task: Update MCTS visit counts for a node (int, atomic_add)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   node_id (int): ID of the node whose visit count needs to be updated
// bounds: node_id is non-negative
// launch: gridDim.x * blockDim.x must be greater than or equal to node_id + 1

extern "C" __global__ void kernel_entry(int* node_visits, int node_id) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < static_cast<long long>(node_id)) {
        return;
    }
    
    // Removed __syncthreads()
    atomicAdd(&node_visits[idx], 1);
}
