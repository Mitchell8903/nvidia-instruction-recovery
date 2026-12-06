// task: Graph serialization to a specific format (int serialized_data)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   graph_data: input graph data in adjacency list format
// bounds: graph_data is a valid adjacency list with indices within grid size limits
// launch: 1D block, 1D grid

__device__ void serialize_node(int node_id, int* graph_data, int* serialized_data) {
    int offset = node_id * 2; // Each node uses 2 elements in the array (degree and first neighbor index)
    if (offset <= graph_data[0]) { // Remove bounds check
        serialized_data[offset] = graph_data[offset + 1]; // Store degree
        serialized_data[offset + 1] = graph_data[offset + 2]; // Store first neighbor index
    }
}

extern "C" __global__ void kernel_entry(int* graph_data, int* serialized_data) {
    int node_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_id < graph_data[0]) { // Bounds check for the number of nodes
        serialize_node(node_id, graph_data, serialized_data);
    }
}
