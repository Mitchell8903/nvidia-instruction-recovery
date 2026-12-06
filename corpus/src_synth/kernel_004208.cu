// task: Topological Sort phase: in-degree decrement (int in_degree)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   graph: pointer to adjacency list of the graph (input), 
//         in_degrees: pointer to in-degrees array (input/output)
// bounds: graph and in_degrees are valid for indices [0, num_nodes-1]
// launch: each block should process a subset of nodes
extern "C" __global__ void kernel_entry(int* graph, int* in_degrees, int num_nodes) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    // Process the adjacency list for the current node
    int offset = node * 2; // Assuming each node has at most 2 edges
    int neighbor1 = graph[offset];
    int neighbor2 = graph[offset + 1];

    // Removed __syncthreads() here to create a RAW race
    if (neighbor1 != -1) {
        atomicSub(&in_degrees[neighbor1], 1);
    }
    if (neighbor2 != -1) {
        atomicSub(&in_degrees[neighbor2], 1);
    }

    __syncthreads();
}
