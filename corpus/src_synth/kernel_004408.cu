// task: Graph querying: checking if a specific edge exists (bool edge_exists)
// injection_type: safe

#include <cuda_runtime.h>

// args:   src_id [source node ID], dst_id [destination node ID], edge_data [array of edge data]
// bounds: src_id, dst_id are within valid node range; edge_data is large enough to hold all edges
// launch: grid-stride loop over all nodes

extern "C" __global__ void kernel_entry(int src_id, int dst_id, const int* edge_data) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    int num_nodes = edge_data[0];

    if (idx < num_nodes) {
        int start = edge_data[idx * 2 + 1];
        int end = edge_data[idx * 2 + 2];
        bool exists = false;

        for (int i = start; i < end && !exists; ++i) {
            int neighbor = edge_data[i + 3];
            if (neighbor == dst_id) {
                exists = true;
            }
        }

        // Assuming there's a way to communicate the result back to host (e.g., atomic write to global memory)
    }
}
