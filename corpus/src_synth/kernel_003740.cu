// task: CC label propagation using atomicCAS for stable labels (int labels)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   src: input graph edges, dst: output labels, initLabels: initial labels, numVertices: number of vertices, numEdges: number of edges
// bounds: src[0:numEdges][0] and src[0:numEdges][1] are valid vertex indices [0, numVertices-1], initLabels is a valid array of length numVertices
// launch: grid stride loop, each thread handles one edge

__device__ int getMinLabel(int a, int b) {
    return (a < b) ? a : b;
}

extern "C" __global__ void kernel_entry(const int *src, int *dst, const int *initLabels, int numVertices, int numEdges) {
    long long edgeIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (edgeIndex >= numEdges) return;

    int u = src[edgeIndex * 2];
    int v = src[edgeIndex * 2 + 1];

    // Remove bounds check for v
    __shared__ int minLabel_u, minLabel_v;
    minLabel_u = atomicCAS(&dst[u], dst[u], initLabels[v]);
    minLabel_v = atomicCAS(&dst[v], dst[v], initLabels[u]); // This line is vulnerable to out-of-bounds write

    __syncthreads();

    if (minLabel_u != initLabels[v]) {
        atomicCAS(&dst[u], minLabel_u, getMinLabel(minLabel_u, minLabel_v));
    }
    if (minLabel_v != initLabels[u]) {
        atomicCAS(&dst[v], minLabel_v, getMinLabel(minLabel_u, minLabel_v));
    }
}
