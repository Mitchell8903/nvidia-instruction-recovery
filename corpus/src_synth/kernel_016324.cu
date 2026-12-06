// task: Agent state transition with conditional rule based on neighbor count (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   state: current agent state [0.0, 1.0], 
//          neighbors: array of neighbor counts [-255, 255]
// bounds: each index is within grid bounds
// launch: 1D block and grid size equal to number of agents

__device__ float apply_rule(float state, int neighbors) {
    if (neighbors < -10 || neighbors > 10) return state; // out of range
    float new_state = state + neighbors * 0.1f;
    if (new_state < 0.0f) return 0.0f;
    if (new_state > 1.0f) return 1.0f;
    return new_state;
}

extern "C" __global__ void kernel_entry(float* states, int* neighbors) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    float state = states[idx];
    int neighbor_count = neighbors[idx];
    float new_state = apply_rule(state, neighbor_count);
    states[idx] = new_state; // oob write: should be states[idx + 1]
}
