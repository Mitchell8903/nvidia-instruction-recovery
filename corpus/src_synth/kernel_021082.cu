// task: Compute generalized advantage estimate (GAE) for a trajectory (float, in-place)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    float* rewards,
    float* advantages,
    float gamma,
    float lam,
    int maxSteps
) {
    const int step = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (step >= maxSteps - 1) return;

    float delta = rewards[step] + gamma * advantages[step + 1] - advantages[step];
    advantages[step] = delta + gamma * lam * advantages[step + 1];

    // Removed __syncthreads() to introduce WAR race
}
