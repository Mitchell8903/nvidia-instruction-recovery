// task: Bellman-Ford update for a subset of edges (float distances)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_dists - float* : distance array
// bounds: gridIdx * blockDim.x < numVertices
// launch: 1D grid, block size <= numVertices

__device__ __forceinline__ void updateDist(float& dist, const float newDist) {
    if (newDist < dist) {
        dist = newDist;
    }
}

extern "C" __global__ void kernel_entry(
    float* d_dists,
    int numVertices,
    int* edgeSrcs,
    int* edgeDsts,
    float* edgeWeights,
    int numEdges
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numVertices) {
        for (int i = 0; i < numEdges; ++i) {
            if (edgeSrcs[i] == idx) {
                updateDist(d_dists[edgeDsts[i]], d_dists[idx] + edgeWeights[i]);
            }
        }
    }
}
