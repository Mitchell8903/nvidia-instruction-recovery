// task: Calculate angular distance between agent and target orientation (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* agents - [out] angular distances for each agent
// bounds: agents is allocated with at least n_agents elements
// launch: gridDim.x * blockDim.x >= n_agents

__device__ float computeAngularDistance(float agentOrientation, float targetOrientation) {
    float delta = fmodf(agentOrientation - targetOrientation, 2.0f * M_PI);
    if (delta > M_PI) {
        delta -= 2.0f * M_PI;
    } else if (delta < -M_PI) {
        delta += 2.0f * M_PI;
    }
    return fminf(fabsf(delta), 2.0f * M_PI - fabsf(delta));
}

extern "C" __global__ void kernel_entry(float* agents, float* agentOrientations, float targetOrientation, int n_agents) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_agents) {
        return;
    }

    agents[idx] = computeAngularDistance(agentOrientations[idx], targetOrientation); // Removed __syncthreads()
}
