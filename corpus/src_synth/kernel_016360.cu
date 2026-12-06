// task: Update agent internal hunger from energy consumption (int)
// injection_type: safe

#include <cuda_runtime.h>

__device__ int clamp(int value, int min, int max) {
    return value < min ? min : (value > max ? max : value);
}

extern "C" __global__ void kernel_entry(int* agentHunger, const int* energyConsumption, int numAgents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= numAgents) return;

    // Clamp hunger to avoid negative values
    agentHunger[idx] = clamp(agentHunger[idx] - energyConsumption[idx], 0, INT_MAX);
}
