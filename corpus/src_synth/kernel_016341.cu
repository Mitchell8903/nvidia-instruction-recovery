// task: Schedule agent actions with a fixed time step (int)
// injection_type: oob_write

// args:   dt: int, time step for scheduling
// bounds: none
// launch: grid-stride loop; assumes 1D block and grid

extern "C" __global__ void kernel_entry(int* actions, const float* state, int n_agents) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= n_agents) return;

    // Example: schedule action based on state
    if (state[idx] > 0.5f) {
        actions[idx] = 1;
    } else {
        actions[idx] = 0;
    }
}
