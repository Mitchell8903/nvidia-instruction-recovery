// task: Compute edge collapse costs for half-edge data structure using shared memory
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   src, dest, cost, weights, numEdges, srcOffset, destOffset, weightOffset
// bounds: src and dest are valid pointers, cost is a pointer to float array, weights is a pointer to float array
// launch: grid stride loop over edges, block size should be small enough for shared memory usage

__device__ float computeCost(float weight1, float weight2) {
    return (weight1 + weight2) / 2.0f;
}

extern "C" __global__ void kernel_entry(char* src, char* dest, float* cost, float* weights, int numEdges, int srcOffset, int destOffset, int weightOffset) {
    const int edgeId = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (edgeId >= numEdges) return;

    // Load source and destination indices
    long long srcIndex = *(long long*)(src + edgeId * srcOffset);
    long long destIndex = *(long long*)(dest + edgeId * destOffset);

    // Bounds check for shared memory access
    if (srcIndex < 0 || srcIndex >= numEdges || destIndex < 0 || destIndex >= numEdges) return;

    // Load weights
    float weight1 = *(float*)(weights + srcIndex * weightOffset);
    float weight2 = *(float*)(weights + destIndex * weightOffset);

    // Compute cost and store it (intentionally removed the atomicAdd)
    cost[edgeId] = computeCost(weight1, weight2);
}
