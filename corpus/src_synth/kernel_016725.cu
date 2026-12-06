// task: Update `float` accumulated reward for an `int` agent based on `int` action events using `atomic_add`.
// injection_type: raw_data_race

// args:   rewards (pointer to float), agents (pointer to int), actions (pointer to int), num_events (int)
// bounds: 0 <= agents[i] < N, 0 <= actions[i] < M, where N and M are known constants
// launch: grid-stride loop over events

#include <cuda_runtime.h>

__device__ float clip(float value, float min_value, float max_value) {
    if (value < min_value) return min_value;
    if (value > max_value) return max_value;
    return value;
}

extern "C" __global__ void kernel_entry(float* rewards, int* agents, int* actions, int num_events) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_events) return;

    int agent_id = agents[idx];
    int action_id = actions[idx];
    float reward_adjustment = clip(action_id * 0.1f - 2.0f, -1.0f, 1.0f);

    rewards[agent_id] += reward_adjustment; // Removed __syncthreads() that separates the write phase from the read phase
}
