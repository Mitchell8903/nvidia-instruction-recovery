// task: Update `double` agent position `float3` using `double` precision Euler integration based on `float3` velocity from event.
// injection_type: war_data_race

// args:   d_agentPos: double[3] - Agent's current position
// bounds: none, assumes valid pointers and device execution environment
// launch: grid-stride loop, block size irrelevant

#include <cuda_runtime.h>

__device__ float3 add(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

extern "C" __global__ void kernel_entry(double* d_agentPos, const float3* h_velocity, int numAgents) {
    long long agentIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (agentIdx >= numAgents) return;

    // Bounds check
    if (agentIdx < 0 || agentIdx >= numAgents) return;

    float3 velocity = h_velocity[agentIdx];
    double dt = 1.0; // Example time step, adjust as needed

    // Euler integration update
    d_agentPos[agentIdx * 3] += velocity.x * dt;
    d_agentPos[agentIdx * 3 + 2] += velocity.z * dt; // Swapped the order of read and write
    d_agentPos[agentIdx * 3 + 1] += velocity.y * dt;

    __syncthreads(); // Ensure all threads have written to shared memory
}
