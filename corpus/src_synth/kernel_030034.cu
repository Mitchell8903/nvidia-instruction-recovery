// task: Propagate legalization to neighboring edges in a shared memory buffer (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input_data - pointer to input data in global memory
//         output_data - pointer to output data in global memory
//         num_nodes - number of nodes in the graph
//         edges - pointer to edge list in global memory
//         num_edges - number of edges in the graph
// bounds: num_nodes and num_edges are positive integers
// launch: 1D grid with size equal to num_nodes, 1 block per node

extern "C" __global__ void kernel_entry(float* input_data, float* output_data, int num_nodes, int* edges, int num_edges) {
    const int node_id = blockIdx.x;
    __shared__ float shared_data[32]; // Adjust size as needed for num_nodes

    // Load data into shared memory
    if (node_id < num_nodes) {
        shared_data[threadIdx.x] = input_data[node_id];
    }
    __syncthreads();

    // Propagate legalization to neighboring edges
    int start_index = node_id * 2;
    int end_index = (node_id + 1) * 2;
    if (start_index < num_edges) {
        for (int i = start_index; i <= end_index && i < num_edges; ++i) { // Change from < to <=
            int neighbor_id = edges[i];
            if (neighbor_id >= 0 && neighbor_id < num_nodes) {
                output_data[neighbor_id] += shared_data[threadIdx.x];
            }
        }
    }

    __syncthreads();
}
