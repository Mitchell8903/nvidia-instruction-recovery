// task: Pre-process road network graph for shortest path calculations (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   graph_edges: pointer to an array of edge weights (int)
// bounds: graph_size is the number of edges in the graph, must be a multiple of blockDim.x
// launch: 1D launch with grid size (graph_size + blockDim.x - 1) / blockDim.x and block size blockDim.x

extern "C" __global__ void kernel_entry(int* graph_edges, int graph_size) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int gid = bid * blockDim.x + tid;

    if (gid < graph_size) {
        // Example operation: increment each edge weight by 1 without atomicity
        graph_edges[gid] += 1; // Injected WAW race here
    }
}
