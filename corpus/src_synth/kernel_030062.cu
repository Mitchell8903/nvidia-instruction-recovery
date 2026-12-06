// task: Reconstruct triangle adjacency after a series of randomized edge flips (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   n - number of vertices, edges - input array of edges (pairwise), adj - output adjacency list
// bounds: n > 0, edges length is even and within [0, n)
// launch: grid-stride loop with blockDim.x = 1, blockDim.y = 1, blockDim.z = 1, gridDim.x * blockDim.x >= n, gridDim.y * blockDim.y >= n

extern "C" __global__ void kernel_entry(int n, float* edges, int* adj) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * n) return;

    int v1 = static_cast<int>(edges[idx]);
    int v2 = static_cast<int>(edges[idx + n]);

    if (v1 < 0 || v1 >= n || v2 < 0 || v2 >= n) {
        return;
    }

    adj[v1 * n + v2] = 1; // Removed __syncthreads() here
    adj[v2 * n + v1] = 1; // Removed __syncthreads() here
}
