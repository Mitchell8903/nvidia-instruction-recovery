// task: Bellman-Ford edge relaxation with `__syncthreads()` per block (float distances)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_distances - float* to distances array, d_edgeSrcs - int* to edge source indices,
//         d_edgeDsts - int* to edge destination indices, d_edgeWeights - float* to edge weights,
//         nVertices - int number of vertices, nEdges - int number of edges
// bounds: None
// launch: 1 block with blockDim.x threads

__device__ void relaxDistance(float& distance, float newDistance) {
    if (newDistance < distance) {
        distance = newDistance;
    }
}

extern "C" __global__ void kernel_entry(float* d_distances, int* d_edgeSrcs, int* d_edgeDsts,
                                          float* d_edgeWeights, int nVertices, int nEdges) {
    const long long threadId = blockIdx.x * blockDim.x + threadIdx.x;

    if (threadId >= nEdges) return;

    const int src = d_edgeSrcs[threadId];
    const int dst = d_edgeDsts[threadId];
    const float weight = d_edgeWeights[threadId];

    __syncthreads();

    if (src >= 0 && dst >= 0 && src < nVertices && dst < nVertices) {
        relaxDistance(d_distances[dst], d_distances[src] + weight);
    }

    __syncthreads();
}
