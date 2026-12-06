// task: Kruskal's MST for weighted graphs using `double` precision (double weights)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   graph: edge list of (src, dst, weight), nEdges: number of edges, nNodes: number of nodes
// bounds: src and dst in [0, nNodes-1], weights are doubles
// launch: grid-stride loop over edges, block size should be a multiple of the number of nodes

__device__ int findSet(int* parent, int i) {
    if (parent[i] != i)
        parent[i] = findSet(parent, parent[i]);
    return parent[i];
}

__device__ void unionSets(int* parent, int x, int y) {
    int xroot = findSet(parent, x);
    int yroot = findSet(parent, y);
    if (xroot != yroot)
        parent[xroot] = yroot;
}

extern "C" __global__ void kernel_entry(double* graph, int* parent, double* key, int nEdges, int nNodes) {
    long long edgeIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (edgeIndex < nEdges) {
        int src = static_cast<int>(graph[edgeIndex]);
        int dst = static_cast<int>(graph[edgeIndex + nEdges]); // OOB WRITE HERE
        double weight = graph[edgeIndex + 2 * nEdges];

        __syncthreads();

        // Initialize parent array for union-find
        if (threadIdx.x < nNodes) {
            parent[threadIdx.x] = threadIdx.x;
        }
        __syncthreads();

        if (weight < key[dst]) {
            key[dst] = weight;
            parent[dst] = src;
        }

        __syncthreads();
    }
}
