// task: Update agent's internal state based on fuzzy logic rules (float)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   input_state: float* - Pointer to agent's current state
// bounds: gridDim.x * blockDim.x <= MAX_THREADS
// launch: 1D block size, grid size calculated based on number of agents

__device__ void updateAgentState(float* __restrict__ input_state, int agent_id) {
    // Ensure we do not exceed the bounds
    if (agent_id >= gridDim.x * blockDim.x) return;

    float current_state = input_state[agent_id];
    float new_state = 0.0f;

    // Example fuzzy logic rules
    if (current_state < 0.3f) {
        new_state = current_state + 0.1f;
    } else if (current_state >= 0.3f && current_state < 0.7f) {
        new_state = current_state * 2.0f;
    } else {
        new_state = current_state - 0.1f;
    }

    input_state[agent_id] = new_state; // Missing __syncthreads() here
}

extern "C" __global__ void kernel_entry(float* __restrict__ state, int num_agents) {
    updateAgentState(state, blockIdx.x * blockDim.x + threadIdx.x);
}
