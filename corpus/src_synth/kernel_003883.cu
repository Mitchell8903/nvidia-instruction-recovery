// task: Bellman-Ford with a sparse matrix-vector product for relaxation (float distances)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   dists: output distance vector of size n
//         edges: edge list with 3 columns [src, dst, weight]
//         n: number of nodes
//         m: number of edges
// bounds: n > 0, m > 0, edges[i] within valid node and weight range
// launch: grid-stride loop over all nodes, each thread relaxes one edge
extern "C" __global__ void kernel_entry(float* dists, const int* edges, int n, int m) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (tid >= n) {
        return;
    }

    float min_dist = dists[tid];
    for (int i = 0; i < m; ++i) {
        int src = edges[i * 3];
        int dst = edges[i * 3 + 1];
        float weight = edges[i * 3 + 2];

        if (src == tid && dst >= 0 && dst < n) {
            min_dist = fmin(min_dist, dists[src] + weight);
        }
    }

    // Removed __syncthreads() here
    dists[tid] = min_dist;
}
