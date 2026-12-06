// task: Agent state transition based on external event trigger (int)
// injection_type: safe

#include <cuda_runtime.h>

// args:   int eventTrigger - external event trigger to determine state transition
// bounds: 0 <= eventTrigger < numStates
// launch: N threads, 1 block, N is number of agents

__device__ void transitionState(int* agentStates, int numAgents, int eventTrigger) {
    int agentId = blockIdx.x * blockDim.x + threadIdx.x;
    if (agentId >= numAgents) return;

    __shared__ int sharedStates[256];
    sharedStates[threadIdx.x] = agentStates[agentId];
    __syncthreads();

    int currentState = sharedStates[threadIdx.x];
    int nextState = 0; // Default state transition
    if (eventTrigger == currentState + 1) {
        nextState = currentState + 1;
    } else if (eventTrigger == currentState - 1) {
        nextState = currentState - 1;
    }

    __syncthreads();
    agentStates[agentId] = nextState;
}

extern "C" __global__ void kernel_entry(int* agentStates, int numAgents, int eventTrigger) {
    transitionState(agentStates, numAgents, eventTrigger);
}
