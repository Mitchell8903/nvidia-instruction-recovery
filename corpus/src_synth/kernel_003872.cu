// task: Topological sort with parallel reduction for in-degrees (int order)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   graph: input adjacency list represented as arrays of indices and counts, vertices: number of vertices
// bounds: graph is well-formed, vertices > 0
// launch: 1 block per vertex, grid size = vertices

extern "C" __global__ void kernel_entry(int* indegrees, int** edges, int* edgeCounts, int vertices) {
    const int vertexId = blockIdx.x;

    if (vertexId >= vertices) return;

    // Initialize output
    indegrees[vertexId] = 0;

    // Count in-degrees for the current vertex
    for (int i = 0; i < edgeCounts[vertexId]; ++i) {
        const int neighbor = edges[vertexId][i];
        if (neighbor >= 0 && neighbor < vertices) {
            atomicAdd(&indegrees[neighbor], 1);
        }
    }

    // Perform parallel reduction to sum in-degrees for the current vertex
    __shared__ int sharedInDegree;
    int localSum = indegrees[vertexId];
    int stride = blockDim.x / 2;
    while (stride > 0) {
        if (threadIdx.x < stride) {
            localSum += __shfl_down_sync(0xFFFFFFFF, localSum, stride);
        }
        stride >>= 1;
    }

    // Write the result back to global memory
    if (threadIdx.x == 0) {
        sharedInDegree = localSum;
        // Removed __syncthreads()
        indegrees[vertexId] = sharedInDegree;
    }
}
