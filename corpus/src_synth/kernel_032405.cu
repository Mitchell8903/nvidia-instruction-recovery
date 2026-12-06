// task: Simulate cascading failures in network (int, warp-level synchronization for fault propagation).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   nodes: Number of nodes in the network
// bounds: nodes > 0, grid and block size must allow for at least nodes threads
// launch: Each thread handles one node
extern "C" __global__ void kernel_entry(int* nodes, int* failures) {
    const int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id >= *nodes) return;

    // Check if the node is already failed
    if (failures[node_id] != 0) return;

    // Simulate a failure in the current node
    failures[node_id] = 1;

    // Move sync thread here to cause RAW race
    __syncthreads();

    // Propagate the failure to connected nodes
    for (int i = node_id + 1; i < *nodes; ++i) {
        if (failures[i] != 0) continue;
        failures[node_id] += failures[i];
        if (failures[node_id] > 0) break;
    }

    __syncthreads();
}
