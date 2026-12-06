// task: Closeness centrality considering edge weights (float centrality)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   n          - number of nodes
//         edges      - pointer to array of edges [src, dst, weight]
//         edge_count - number of edges
//         result     - output centrality values for each node
// bounds: n > 0, edges points to a valid array with at least 2 * edge_count elements
// launch: grid stride loop over nodes

__device__ float calculate_centrality(long long node_index, const int* __restrict__ edges, const float* __restrict__ weights, int edge_count) {
    float centrality = 0.0f;
    for (int i = 0; i < edge_count; ++i) {
        if (edges[2 * i] == node_index || edges[2 * i + 1] == node_index) {
            centrality += weights[i];
        }
    }
    return centrality;
}

extern "C" __global__ void kernel_entry(int n, const int* __restrict__ edges, const float* __restrict__ weights, float* __restrict__ result, int edge_count) {
    long long node_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (node_index >= static_cast<long long>(n)) return;

    float centrality = calculate_centrality(node_index, edges, weights, edge_count);
    // Removed __syncthreads()
    atomicAdd(&result[node_index], centrality);
}
