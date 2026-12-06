// task: Update agent internal stress from crowding (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   stressUpdateFactor: float - factor to update agent internal stress by
// bounds: gridDim.x * blockDim.x agents, each with a unique index from 0 to (gridDim.x * blockDim.x) - 1
// launch: one block per agent

extern "C" __global__ void kernel_entry(float* stressUpdateFactor)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check for global memory access
    if (idx < gridDim.x * blockDim.x) {
        float& agentStress = stressUpdateFactor[idx];
        
        // Shared memory buffer to hold the updated stress
        __shared__ float sharedAgentStress[256];
        
        // Load the current stress value into shared memory
        sharedAgentStress[threadIdx.x] = agentStress;
        
        // Update the stress in shared memory (example operation)
        sharedAgentStress[threadIdx.x] += 1.0f; // Placeholder for actual update logic
        
        // Remove the syncthreads() here to introduce a RAW race
        // __syncthreads();
        
        // Write back to global memory
        agentStress = sharedAgentStress[threadIdx.x];
    }
}
