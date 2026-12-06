// task: Calculate next agent state from current state (multi-state, int)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   currentState: Pointer to the array of current agent states.
// bounds: currentState is a 2D array with dimensions [numAgents][stateSize].
// launch: The grid and block sizes must be set such that numAgents % blockDim.x == 0.
extern "C" __global__ void kernel_entry(int* currentState, int* nextState, int numAgents, int stateSize) {
    long long agentIndex = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (agentIndex >= numAgents) return;

    for (int i = 0; i < stateSize; ++i) {
        __syncthreads(); // Remove this barrier
        nextState[agentIndex * stateSize + i] = currentState[agentIndex * stateSize + i];
    }
}
