// task: Graph querying: Eigenvector centrality rank for all nodes (int rank)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   graph_size: int - number of nodes in the graph
// bounds: graph_size > 0
// launch: gridDim.x * blockDim.x >= graph_size

extern "C" __global__ void kernel_entry(int* graph, int graph_size, float tolerance, float* ranks) {
    const int node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= graph_size) return;

    __shared__ float shared_ranks[256];
    float old_rank, new_rank, diff;
    float sum = 0.0f;

    shared_ranks[threadIdx.x] = ranks[node];
    // Removed the __syncthreads() here to introduce the WAR race
    do {
        old_rank = shared_ranks[threadIdx.x];
        sum = 0.0f;
        for (int neighbor = graph[node]; neighbor < graph[node + 1]; neighbor++) {
            int neigh_index = neighbor & 3; // Assuming each node has up to 4 neighbors
            sum += shared_ranks[neigh_index] / graph_size;
        }
        new_rank = sum;
        diff = abs(new_rank - old_rank);
        shared_ranks[threadIdx.x] = new_rank;
        __syncthreads();
    } while (diff > tolerance);

    ranks[node] = shared_ranks[threadIdx.x];
}
