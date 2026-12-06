// task: Agent state transition with memory of past interactions (int)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   agent_state: int*, current_state: int, num_interactions: int, interaction_history: const int*
// bounds: agent_state is allocated and accessible; num_interactions > 0; interaction_history points to valid data
// launch: grid-stride loop over agent_state

__device__ void apply_transition(int* state, int action) {
    // Example transition logic (simple addition)
    *state += action;
}

extern "C" __global__ void kernel_entry(int* agent_state, int current_state, int num_interactions, const int* interaction_history) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < num_interactions) {
        apply_transition(agent_state, interaction_history[idx]);
    }
    
    // Inject barrier divergence
    __syncthreads();
}
