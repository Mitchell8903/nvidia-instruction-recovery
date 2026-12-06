// task: Bellman-Ford relaxation step (half, edge list, fused activation).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   d_dists - output distances, d_prevs - previous vertices, edges - edge list, nNodes - number of nodes, nEdges - number of edges
// bounds: nNodes and nEdges are positive integers, edges array is [src, dst, weight]
// launch: gridDim.x * blockDim.x should be at least nNodes

__device__ __forceinline__ float activate(float val) {
    return max(val, 0.0f);
}

extern "C" __global__ void kernel_entry(float* d_dists, int* d_prevs, const int* edges, long long nNodes, long long nEdges) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nNodes) return;

    float distNew = 0.0f;
    for (long long e = 0; e < nEdges; ++e) {
        const int src = edges[e * 3];
        const int dst = edges[e * 3 + 1]; // Shift index by +1
        const float weight = static_cast<float>(edges[e * 3 + 2]);

        if (src == idx && d_dists[src] != -1.0f) {
            distNew = activate(d_dists[src] + weight);
        }
    }

    __syncthreads();
    if (distNew < d_dists[idx]) {
        d_dists[idx] = distNew;
        d_prevs[idx] = idx; // or some sentinel value indicating relaxation
    }
}
