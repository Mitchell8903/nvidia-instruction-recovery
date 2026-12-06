// task: Evaluate custom fitness (float) that depends on neighbors' positions.
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float calculateFitness(float pos1, float pos2) {
    return abs(pos1 - pos2);
}

extern "C" __global__ void kernel_entry(float* pos, float* fitness, int* ids, int numPoints, int numNeighbors) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numPoints) {
        return;
    }
    
    float currentPos = pos[idx];
    float bestFitness = -1.0f;
    
    for (int i = 0; i <= numNeighbors; ++i) { // Change from '<' to '<='
        int neighborId = ids[idx * numNeighbors + i];
        
        if (neighborId >= numPoints) {
            continue;
        }
        
        float neighborPos = pos[neighborId];
        float dist = calculateFitness(currentPos, neighborPos);
        
        if (dist > bestFitness) {
            bestFitness = dist;
        }
    }
    
    fitness[idx] = bestFitness;
}
