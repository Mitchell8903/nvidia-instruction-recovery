// task: Transition `int` agent state (e.g., waiting -> busy) in global memory array (atomic_exch)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   state_ptr - pointer to global memory array of agent states (int)
//         agent_id  - index of the agent whose state needs to be transitioned (int)
// bounds: state_ptr points to valid memory; agent_id is within the bounds of the array
// launch: single block with a single thread

extern "C" __global__ void kernel_entry(int* state_ptr, int agent_id) {
    if (agent_id >= 0 && agent_id < gridDim.x * blockDim.x) {
        atomicExch(&state_ptr[agent_id], 1); // Transition state from waiting to busy
    }
}
