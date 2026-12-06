// task: Calculate log-likelihood for a Bayesian reinforcement learning agent (float, policy parameters)
// injection_type: waw_data_race

#include <cuda_runtime.h>
#define MAX_THREADS 256

__device__ float log_likelihood(float* policy_params, const int action_index, const int num_actions) {
    float likelihood = 0.0f;
    for (int i = 0; i < num_actions; ++i) {
        if (i == action_index) {
            likelihood += policy_params[i];
        } else {
            likelihood -= policy_params[i];
        }
    }
    return likelihood;
}

extern "C" __global__ void kernel_entry(float* log_likelihoods, float* policy_params, const int action_indices[], const int num_actions, const int num_agents) {
    long long agent_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_idx >= num_agents) return;

    int action_index = action_indices[agent_idx];
    log_likelihoods[agent_idx] = policy_params[agent_idx * num_actions + action_index]; // Removed atomicAdd
}
