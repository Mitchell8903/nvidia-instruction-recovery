// task: Initialize pheromone matrix with specific inverse distance heuristic (float).
// injection_type: safe

#include <cuda_runtime.h>

// args:   pPheroMatrix - output pheromone matrix, float*
//        pDistMatrix  - input distance matrix, float*
//        n            - size of the matrix, int
// bounds: n > 0
// launch: dynamic; min threads per block is n

__device__ void inverseDistanceHeuristic(float& phero, float dist) {
    if (dist > 0.0f) {
        phero = 1.0f / dist;
    } else {
        phero = 0.0f;
    }
}

extern "C" __global__ void kernel_entry(float* pPheroMatrix, const float* pDistMatrix, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < n * n) {
        int row = idx / n;
        int col = idx % n;

        inverseDistanceHeuristic(pPheroMatrix[idx], pDistMatrix[idx]);
    }
}
