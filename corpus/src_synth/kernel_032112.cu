// task: Bellman-Ford relaxation step (float, edge list, in-place update).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   d_dist - output distance array, h_edges - input edge list, n_nodes - number of nodes, n_edges - number of edges, max_distance - maximum possible distance
// bounds: 0 <= d_dist[i] <= max_distance for all i in [0, n_nodes), 0 <= h_edges[e].src < n_nodes, 0 <= h_edges[e].dest < n_nodes for all e in [0, n_edges)
// launch: (n_nodes, 1)

struct Edge {
    int src;
    int dest;
    float weight;
};

extern "C" __global__ void kernel_entry(float* d_dist, const Edge* h_edges, int n_nodes, int n_edges) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < n_nodes) {
        for (int e = 0; e < n_edges; ++e) {
            if (h_edges[e].src == index) {
                float new_dist = d_dist[index] + h_edges[e].weight;
                if (new_dist < d_dist[h_edges[e].dest]) {
                    d_dist[h_edges[e].dest] = new_dist;
                }
            }
        }

        if (threadIdx.x % 2 == 0) { // Divergent barrier
            __syncthreads();
        }
    }
}
