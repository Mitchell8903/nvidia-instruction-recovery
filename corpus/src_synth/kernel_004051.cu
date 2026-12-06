// task: SSSP multiple source calculation (batch mode) for float distances
// injection_type: safe

#include <cuda_runtime.h>

// args:   dists: input distance matrix, sources: array of source indices, out: output distance matrix
// bounds: dists is [numSources * numVertices][numVertices], sources is [numSources], out is same shape as dists
// launch: [numSources] threads per block, [1] blocks

extern "C" __global__ void kernel_entry(float* dists, int* sources, float* out) {
    const int src = blockIdx.x;
    const int dstIdx = threadIdx.x;

    if (dstIdx >= blockDim.x || src >= gridDim.x) return;

    const int numVertices = blockDim.x * gridDim.x;
    long long dstOffset = static_cast<long long>(src) * numVertices + dstIdx;

    float minDist = dists[dstOffset];
    for (int i = 0; i < numVertices; ++i) {
        long long offset = src * numVertices + i;
        if (dists[offset] < minDist) minDist = dists[offset];
    }

    out[dstOffset] = minDist;

    __syncthreads();
}
