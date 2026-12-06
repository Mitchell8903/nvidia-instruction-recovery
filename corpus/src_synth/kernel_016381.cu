// task: Update agent mental state based on interactions (int)
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ void updateAgentState(int* __restrict__ agentState, const int* __restrict__ interaction) {
    int agentId = blockIdx.x * blockDim.x + threadIdx.x;
    if (agentId >= 0 && agentId <= gridDim.x * blockDim.x) { // Change '<' to '<='
        agentState[agentId] += interaction[agentId];
    }
}

extern "C" __global__ void kernel_entry(int* __restrict__ agentState, const int* __restrict__ interaction) {
    updateAgentState(agentState, interaction);
}
