// task: Search a spectral library using Manhattan distance (float, batched)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   query: float*, size_t qSize: number of queries, lib: float*, size_t lSize: number of library items, dim: int: dimensionality, result: int*, distance: float*
// bounds: qSize > 0, lSize > 0, dim > 0
// launch: grid-stride loop with qSize blocks and 1 thread per block

__device__ float manhattanDistance(float* a, float* b, int dim) {
    float dist = 0.0f;
    for (int d = 0; d < dim; ++d) {
        dist += fabsf(a[d] - b[d]);
    }
    return dist;
}

extern "C" __global__ void kernel_entry(float* query, size_t qSize, float* lib, size_t lSize, int dim, int* result, float* distance) {
    size_t qIdx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (qIdx >= qSize) return;

    float minDist = __FLT_MAX__;
    int minIndex = -1;

    for (size_t lIdx = 0; lIdx < lSize; ++lIdx) {
        float dist = manhattanDistance(&query[qIdx * dim], &lib[lIdx * dim], dim);
        if (dist < minDist) {
            minDist = dist;
            minIndex = static_cast<int>(lIdx);
        }
    }

    // Introduce barrier divergence
    if (threadIdx.x % 2 == 0) { __syncthreads(); }

    result[qIdx] = minIndex;
    distance[qIdx] = minDist;
}
