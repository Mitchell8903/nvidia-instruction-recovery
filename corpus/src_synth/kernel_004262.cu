// task: Subgraph isomorphism: Ullmann algorithm refinement step (bool mapping)
// injection_type: safe

#include <cuda_runtime.h>

// args:   A: host pointer to adjacency matrix of graph A, B: host pointer to adjacency matrix of graph B, mapping: device pointer to current mapping, visitedA: device pointer to visited nodes in graph A, visitedB: device pointer to visited nodes in graph B, matchCount: output parameter for the number of matched edges
// bounds: Graphs A and B have at most 1024 vertices. Both adjacency matrices are square and of size (vertices x vertices). mapping is a device array of length vertices initialized to -1.
// launch: Launch with grid size equal to the number of vertices in graph B, block size 32

extern "C" __global__ void kernel_entry(const int* A, const int* B, int* mapping, bool* visitedA, bool* visitedB, int& matchCount) {
    const int n = blockDim.x * gridDim.x;
    const int vertexB = blockIdx.x;

    if (vertexB >= n) return;

    __shared__ bool sharedVisitedA[32];
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        sharedVisitedA[i] = visitedA[i];
    }
    __syncthreads();

    int matchCountLocal = 0;
    for (int vertexA = 0; vertexA < n; ++vertexA) {
        if (sharedVisitedA[vertexA]) continue;

        if (A[vertexA * n + vertexB] && B[mapping[vertexA] * n + vertexB]) {
            sharedVisitedA[vertexA] = true;
            matchCountLocal++;
        }
    }

    __syncthreads();
    atomicAdd(&matchCount, matchCountLocal);
}
