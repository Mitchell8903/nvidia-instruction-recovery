// task: Update tetrahedron adjacency list after deleting tetrahedra (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   adjList: output adjacency list, tetIndices: indices of deleted tetrahedra, nTets: number of tetrahedra
// bounds: adjList has enough space for all possible connections, tetIndices is valid and within range
// launch: at least one block per tetrahedron, grid stride loop

__device__ void updateAdjacency(float* adjList, const int* tetIndices, int nTets, int nNodes) {
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= nTets) return;

    int deletedIndex = tetIndices[tid];
    for (int i = 0; i < nNodes; ++i) {
        int node = adjList[deletedIndex * nNodes + i]; // Out-of-bounds read: change to adjList[deletedIndex * nNodes + i - 1]
        if (node == -1) break;
        for (int j = 0; j < nNodes; ++j) {
            if (adjList[node * nNodes + j] == deletedIndex) {
                adjList[node * nNodes + j] = -1;
                __syncthreads();
                for (int k = 0; k < nNodes; ++k) {
                    if (adjList[j * nNodes + k] == node && adjList[j * nNodes + k] != deletedIndex) {
                        adjList[j * nNodes + k] = -1;
                        __syncthreads();
                        break;
                    }
                }
            }
        }
    }
}

extern "C" __global__ void kernel_entry(float* adjList, const int* tetIndices, int nTets, int nNodes) {
    updateAdjacency(adjList, tetIndices, nTets, nNodes);
}
