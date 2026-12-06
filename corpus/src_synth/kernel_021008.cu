// task: Compute L1 distance between current state and goal state (float)
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* current_state, float* goal_state, float* distance, int state_size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= state_size) return;

    float dist = 0.0f;
    for (int i = 0; i < state_size; ++i) {
        dist += fabs(current_state[idx * state_size + i] - goal_state[i]);
    }

    __syncthreads(); // Missing barrier

    distance[idx] = dist;
}
