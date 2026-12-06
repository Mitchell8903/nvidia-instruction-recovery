// task: Evaluate agent behavior rule set (if-else, int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   state: current agent state [0, 255], action: possible actions [0, 3]
// bounds: grid size is at least 1x1, block size is multiple of (1,1)
// launch: N threads, one per agent

__device__ int evaluate_rule_set(int state, int action) {
    if (state < 128) {
        return action == 0 ? 1 : 0;
    } else {
        return action == 1 ? 1 : 0;
    }
}

extern "C" __global__ void kernel_entry(int* states, int* actions, int* results, long long num_agents) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_agents) {
        int state = states[idx];
        int action = actions[idx];
        results[idx] = evaluate_rule_set(state, action); // No bounds check
    }
}
