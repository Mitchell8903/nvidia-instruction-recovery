// task: Evaluate complex agent decision-making process (float, multiple rules)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   in_data: input data array of floats
//         rule_weights: weight array for different rules (same length as num_rules)
//         out_decision: output decision float
// bounds: in_data and rule_weights are valid pointers, indices are non-negative and within bounds
// launch: gridDim.x * blockDim.x >= number_of_agents

__device__ float apply_rule(float data, float weight) {
    // Example rule: multiply data by weight
    return data * weight;
}

extern "C" __global__ void kernel_entry(const float* in_data, const float* rule_weights, float* out_decision) {
    int agent_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (agent_id >= gridDim.x * blockDim.x) {
        return; // Early exit for threads outside the valid range
    }

    float decision = 0.0f;
    int num_rules = sizeof(rule_weights) / sizeof(rule_weights[0]);

    for (int rule_idx = 0; rule_idx < num_rules; ++rule_idx) {
        if (agent_id >= gridDim.x * blockDim.x) {
            break; // Break early to avoid invalid memory access
        }

        decision += apply_rule(in_data[agent_id], rule_weights[rule_idx]);
    }

    out_decision[agent_id] = decision; // Remove __syncthreads()
}
