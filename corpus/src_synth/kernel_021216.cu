// task: Compute the difference between current and previous agent position (float3)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float3* pos - output positions, float3* prevPos - input previous positions, int numAgents - number of agents
// bounds: numAgents > 0
// launch: (numAgents + blockDim.x - 1) / blockDim.x, 1

__device__ __forceinline__ void computeDifference(float3& diff, const float3& pos, const float3& prevPos) {
    diff.x = pos.x - prevPos.x;
    diff.y = pos.y - prevPos.y;
    diff.z = pos.z - prevPos.z;
}

extern "C" __global__ void kernel_entry(float3* pos, float3* prevPos, int numAgents) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= numAgents) return;

    float3 diff;
    computeDifference(diff, pos[idx], prevPos[idx]);

    // Removed __syncthreads() here
    pos[idx] = diff;  // Race condition occurs here due to missing barrier
}
