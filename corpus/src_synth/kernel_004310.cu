// task: Graph pattern matching: frequent subgraph mining (int subgraph_id)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(char* d_graph, int graph_size, int subgraph_id) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= graph_size) return;

    // Perform frequent subgraph mining operations here
    // Example: Check if the current node matches the subgraph pattern
    if (d_graph[idx] == subgraph_id) {
        // Subgraph match found
    }

    // Introduce a RAW data race by removing the __syncthreads()
}
