// task: Simulate agent resource consumption based on internal state (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *state - pointer to agent state
// bounds: none
// launch: one block per agent, with grid size equal to number of agents
extern "C" __global__ void kernel_entry(float *state) {
    const int idx = blockIdx.x;
    __shared__ float shared_state[1];

    // Load state into shared memory
    shared_state[0] = state[idx];
    __syncthreads();

    // Simulate resource consumption (example operation)
    shared_state[0] *= 0.95f; // Reduce resource by 5%

    // Write back to global memory with out-of-bounds write
    state[idx + 1] = shared_state[0]; // Out-of-bounds write
}
