// task: Single-source shortest path on graph (float, Bellman-Ford, edge list)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dists: float array of distances to all nodes, n: number of nodes, edges: pointer to edge struct, num_edges: number of edges
// bounds: dists must be initialized with a known distance to source and INF (a large value) to other nodes; edges must have valid src, dst, weight
// launch: grid-stride loop over all nodes; block size can vary but should cover at least one node per thread

struct Edge {
    int src;
    int dst;
    float weight;
};

extern "C" __global__ void kernel_entry(float* dists, int n, const Edge* edges, int num_edges) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid >= n) return;

    __shared__ float shared_dists[1];
    shared_dists[0] = dists[tid];

    for (int i = 0; i < num_edges; ++i) {
        const int src = edges[i].src;
        const int dst = edges[i].dst;
        const float weight = edges[i].weight;

        if (src == tid && shared_dists[0] + weight < dists[dst]) {
            dists[dst] = shared_dists[0] + weight;  // Race condition here
        }
    }

    __syncthreads();
}
