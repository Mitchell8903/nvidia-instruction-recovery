// task: Compute the log-probability of an action given a policy output (float, log)
// injection_type: oob_read

// args:   policy_output: float array of policy outputs, action_indices: int array of action indices, log_probs: float array to store the log-probabilities, num_actions: int number of actions, batch_size: int size of the batch
// bounds: policy_output and action_indices are valid for [0, batch_size-1] and each element in action_indices is within [0, num_actions-1]
// launch: gridDim.x * blockDim.x >= batch_size

extern "C" __global__ void kernel_entry(float* policy_output, int* action_indices, float* log_probs, int num_actions, int batch_size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx < batch_size) {
        int action_index = action_indices[idx];
        if (action_index >= 0 && action_index <= num_actions) { // Change to allow out-of-bounds read
            long long offset = static_cast<long long>(idx) * num_actions + action_index + 1; // Shift index by +1
            float policy_value = policy_output[offset];
            log_probs[idx] = __logf(policy_value);
        }
    }
}
