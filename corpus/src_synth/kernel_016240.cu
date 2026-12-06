// task: Agent state transition with probabilistic rule using random number (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

__device__ float transition_rule(float current_state, float random_value) {
    // Example probabilistic rule: if random value > 0.5, state increases by 1; otherwise, it remains unchanged
    return (random_value > 0.5f) ? current_state + 1.0f : current_state;
}

extern "C" __global__ void kernel_entry(float* states, float* random_values, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < N) {
        float old_state = states[idx];
        float new_state = transition_rule(old_state, random_values[idx]);
        states[idx] = new_state; // Removed __syncthreads() here
    }
}
