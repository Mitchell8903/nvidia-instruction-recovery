// task: Graph modification: remove specific int edges from adjacency list
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   adjListDevice: device pointer to the adjacency list
//         degreeDevice: device pointer to the degrees of each vertex
//         numVertices: number of vertices in the graph
//         edgesToRemove: array of edge indices to remove, sorted and unique
//         numEdgesToRemove: number of edges to remove
// bounds: 0 <= edgesToRemove[i] < degreeDevice[i]
// launch: (numVertices + blockDim.x - 1) / blockDim.x blocks, with block size multiple of 32

extern "C" __global__ void kernel_entry(int* adjListDevice, int* degreeDevice, int numVertices, int* edgesToRemove, int numEdgesToRemove) {
    int tid = threadIdx.x;
    int vid = blockIdx.x * blockDim.x + tid;

    if (vid >= numVertices) {
        return;
    }

    __shared__ int adjListShared[256];
    __shared__ int degreeShared;
    
    if (tid == 0) {
        degreeShared = degreeDevice[vid];
        for (int i = 0; i < min(degreeShared, blockDim.x); ++i) {
            adjListShared[i] = adjListDevice[vid + i]; // Injection: Shift index by +1
        }
    }
    __syncthreads();

    int edgeIdxToRemove = -1;
    if (tid < numEdgesToRemove && edgesToRemove[tid] < degreeShared) {
        edgeIdxToRemove = edgesToRemove[tid];
    }

    for (int i = 0; i < degreeShared; ++i) {
        if (adjListShared[i] > edgeIdxToRemove) {
            adjListShared[i]--;
        }
    }

    if (tid < min(degreeShared, blockDim.x)) {
        adjListDevice[vid + tid] = adjListShared[tid];
    }
}
