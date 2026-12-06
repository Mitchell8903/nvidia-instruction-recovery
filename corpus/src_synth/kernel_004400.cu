// task: Graph querying: counting number of independent sets (int count)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   graph_edges: pointer to array of edges (src, dst), num_nodes: number of nodes in the graph, max_degree: maximum degree of any node
// bounds: num_nodes > 0, max_degree > 0, graph_edges points to a valid array with at least num_nodes * max_degree elements
// launch: grid size (num_nodes / blockDim.x + 1), block size (blockDim.x)
extern "C" __global__ void kernel_entry(int* graph_edges, int num_nodes, int max_degree) {
    int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= num_nodes) return;

    int count = 0;
    for (int i = 0; i < max_degree; ++i) {
        int neighbor = __ldg(&graph_edges[node * max_degree + i]);
        if (neighbor == -1) break;
        if (neighbor >= node) continue; // avoid double counting
        count++;
    }

    // Shared memory for reduction
    __shared__ int partial_counts[256];
    int tid = threadIdx.x;
    partial_counts[tid] = count;
    __syncthreads();

    // Reduce within block
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            partial_counts[tid] += partial_counts[tid + s];
        }
        __syncthreads();
    }

    // Write result to global memory without atomic operation
    count = partial_counts[0]; // Remove atomicAdd and replace with plain write
}
