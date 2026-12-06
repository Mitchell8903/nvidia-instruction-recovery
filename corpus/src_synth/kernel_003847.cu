// task: Topological sort for nodes with zero in-degree (int order)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   nodes: Input array of node indices to be sorted
// bounds: 0 <= nodes[i] < num_nodes for all i
// launch: Each thread processes one node with zero in-degree

extern "C" __global__ void kernel_entry(int* nodes, int num_nodes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_nodes) return;

    // Assume nodes[idx] has zero in-degree
    int out_degree = 0;
    for (int i = 0; i < num_nodes; ++i) {
        if (nodes[i] == idx) {
            out_degree++;
        }
    }

    // Only write the node to its correct position if it has zero in-degree
    if (out_degree == 0) {
        nodes[idx] = idx + threadIdx.x; // WAW race introduced here
    }
}
