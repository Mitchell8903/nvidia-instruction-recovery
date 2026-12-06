// task: Calculate potential field for agent navigation (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float calculatePotential(float x, float y, float targetX, float targetY) {
    float dx = x - targetX;
    float dy = y - targetY;
    return sqrtf(dx * dx + dy * dy);
}

extern "C" __global__ void kernel_entry(float* potentialField, const float* positions, const float* targets, int numAgents, float scale) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numAgents) return;

    float x = positions[idx];
    float y = positions[numAgents + idx];
    float targetX = targets[idx];
    float targetY = targets[numAgents + idx];

    __syncthreads(); // Missing barrier here
    float potential = calculatePotential(x, y, targetX, targetY);
    potentialField[idx] = potential * scale;
}
