// task: Apply a repulsive force between agents below a threshold distance (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ float calculateRepulsion(float distance, float threshold, float strength) {
    if (distance < threshold) {
        return -strength * (threshold - distance);
    }
    return 0.0f;
}

extern "C" __global__ void kernel_entry(char* agents, float* repulsions, int numAgents, float threshold, float strength) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numAgents) return;

    float totalRepulsion = 0.0f;
    for (int i = 0; i < numAgents; ++i) {
        if (i == idx) continue;
        float distance = sqrtf((agents[idx * 3 + 0] - agents[i * 3 + 0]) * (agents[idx * 3 + 0] - agents[i * 3 + 0])
                               + (agents[idx * 3 + 1] - agents[i * 3 + 1]) * (agents[idx * 3 + 1] - agents[i * 3 + 1])
                               + (agents[idx * 3 + 2] - agents[i * 3 + 2]) * (agents[idx * 3 + 2] - agents[i * 3 + 2]));
        totalRepulsion += calculateRepulsion(distance, threshold, strength);
    }

    // WAW data race vulnerability introduced here
    repulsions[0] = totalRepulsion; // Removed the threadIdx.x check and replaced with a non-atomic write to the same address
}
