// task: Update `int` agent's `int` current action using `int` action ID from a `global lookup array` based on `int` state.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   int* agents: pointer to agent data (each agent has an int state), 
//         int* actions: pointer to action IDs, 
//         int* lookup: global lookup array mapping states to actions
// bounds: 0 <= agents[i] < sizeof(lookup) / sizeof(int)
// launch: grid-stride loop over agents

extern "C" __global__ void kernel_entry(int* agents, int* actions, const int* lookup) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(gridDim.x) * blockDim.x) return;

    int state = agents[idx];
    if (state >= 0 && state < static_cast<int>(sizeof(lookup) / sizeof(int))) {
        actions[idx] = lookup[state]; // removed __syncthreads()
    } else {
        actions[idx] = -1; // invalid action if state is out of bounds
    }
}
