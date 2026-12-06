// task: Calculate resource depletion for agents in a region (float)
// injection_type: safe

#include <cuda_runtime.h>

// args:   float* resources - input array of agent resources
//         float* depletionRates - input array of depletion rates per tick
//         float* newResources - output array to store updated resource levels
// bounds: resources and depletionRates have the same length, at least 1 element
// launch: gridDim.x * blockDim.x must be greater than or equal to the number of agents

__device__ float updateResource(float currentResource, float depletionRate) {
    return fmaxf(0.0f, currentResource - depletionRate);
}

extern "C" __global__ void kernel_entry(float* resources, float* depletionRates, float* newResources, int numAgents) {
    long long agentIndex = blockIdx.x * blockDim.x + threadIdx.x;

    if (agentIndex >= static_cast<long long>(numAgents)) {
        return;
    }

    float currentResource = resources[agentIndex];
    float depletionRate = depletionRates[agentIndex];

    newResources[agentIndex] = updateResource(currentResource, depletionRate);
}
