// task: Compute the expected value of a state-action pair (float, int)
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   state_value: float - current state value, action_index: int - index of the action taken
// bounds: state_value is assumed to be within [-1e9, 1e9], action_index is within [0, num_actions-1]
// launch: kernel should be launched with one block per unique (state_value, action_index) pair

__device__ float compute_expected_value(float state_value, int action_index) {
    // Example expected value computation
    return state_value * (action_index + 1.0f);
}

extern "C" __global__ void kernel_entry(float* expected_values, const float* state_values, const int* action_indices, int num_pairs) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_pairs) {
        int action_index = action_indices[idx];
        float state_value = state_values[idx];
        float expected_value = compute_expected_value(state_value, action_index);
        expected_values[idx] = expected_value; // OOB read introduced here
    }
}
