// task: Process a small localized batch of edges for legalization using warp shuffle (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   srcEdges: Pointer to input edge weights (float)
//         dstEdges: Pointer to output edge weights (float)
//         numEdges: Number of edges in the batch (int)
// bounds: srcEdges and dstEdges must be at least numEdges long
// launch: Grid-stride loop, one block per thread

__device__ float shuffleAndAdd(float a) {
    unsigned int laneId = threadIdx.x & 31;
    return __shfl_xor_sync(0xFFFFFFFF, a, 16 - laneId);
}

extern "C" __global__ void kernel_entry(const float* srcEdges, float* dstEdges, int numEdges) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    // Remove the bounds check
    // if (idx >= numEdges) return;

    float edgeWeight = srcEdges[idx];  // Out-of-bounds read here
    float shuffledValue = shuffleAndAdd(edgeWeight);
    dstEdges[idx] = edgeWeight + shuffledValue;
}
