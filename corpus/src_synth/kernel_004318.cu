// task: Graph querying: finding common neighbors (int common_neighbor_count)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   G: graph adjacency matrix, n: number of nodes, u: query node
// bounds: G is square, n > 0, u < n
// launch: one block per node
extern "C" __global__ void kernel_entry(const int* G, int n, int u, int* common_neighbor_count) {
    const int tid = threadIdx.x;
    if (tid >= n) return;

    // Initialize shared memory for neighbors of u and tid
    __shared__ int u_neighbors[32];
    __shared__ int tid_neighbors[32];

    // Load neighbors of u and tid into shared memory
    u_neighbors[tid] = G[u * n + tid];
    tid_neighbors[tid] = G[tid * n + u];

    __syncthreads();

    // Count common neighbors using grid-stride loop
    int count = 0;
    for (long long i = tid; i <= n; i += blockDim.x) {  // Modify bounds guard
        if (u_neighbors[i % blockDim.x] != 0 && tid_neighbors[i % blockDim.x] != 0) {
            count++;
        }
    }

    // Write result to global memory
    atomicAdd(&common_neighbor_count[tid], count);
}
