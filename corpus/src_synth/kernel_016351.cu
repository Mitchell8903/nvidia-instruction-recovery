// task: Identify agents with high stress levels for intervention (float)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   stressThreshold: float threshold for identifying high stress
// bounds: grid size should be large enough to cover all agents, block size is fixed at 256 threads per block
// launch: gridDim.x * blockDim.x >= total number of agents

extern "C" __global__ void kernel_entry(float* stressLevels, float stressThreshold, char* highStressFlags) {
    const int agentIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (agentIdx < gridDim.x * blockDim.x) {
        __shared__ float sharedStress[256];
        sharedStress[threadIdx.x] = stressLevels[agentIdx]; // Out-of-bounds read here
        __syncthreads();

        if (sharedStress[threadIdx.x] > stressThreshold) {
            highStressFlags[agentIdx] = 1;
        } else {
            highStressFlags[agentIdx] = 0;
        }
    }
}
