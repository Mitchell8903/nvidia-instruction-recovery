// task: Apply a force to an agent based on environmental friction (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   float *forces - output forces array; const float *envFriction - environmental friction values; int numAgents - number of agents;
// bounds: numAgents > 0, forces and envFriction are valid for [0, numAgents)
// launch: (numAgents + blockDim.x - 1) / blockDim.x blocks, at least one block

__device__ float applyForce(float agentSpeed, float friction) {
    return agentSpeed * (1.0f - friction);
}

extern "C" __global__ void kernel_entry(float *forces, const float *envFriction, int numAgents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numAgents) return;

    forces[idx] = applyForce(envFriction[idx], forces[idx]);  // Removed __syncthreads()
}
