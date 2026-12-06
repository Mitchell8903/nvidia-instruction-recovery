// task: Graph querying: listing nodes in a matching (int node_id)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   node_id - int, target node ID to match
// bounds: grid size and block size can vary; node_id is valid
// launch: any positive grid/block size

extern "C" __global__ void kernel_entry(int* nodes, int num_nodes, int node_id) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < static_cast<long long>(num_nodes)) {
        if (nodes[idx] == node_id) {
            // WAW data race vulnerability: non-atomic write instead of atomic operation
            nodes[idx] = 123;  // Replace with a plain write to introduce the race

            // No additional synchronization or checks to prevent the race
        }
    }
}
