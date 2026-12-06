// task: Batch process `int` agent decisions using a `float` probability lookup table in global memory, updating `int` agent states.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   decisions (input): int* - array of agent decisions
//         probabilities (input): float* - 2D array of probability lookup table
//         states (output): int* - array of agent states to be updated
// bounds: decisions and states have the same size, which is N agents.
// launch: grid stride loop over all agents

extern "C" __global__ void kernel_entry(int* decisions, float* probabilities, int* states, int num_agents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    int decision = decisions[idx];
    if (decision < 0 || decision >= num_agents) return;

    float prob = probabilities[decision * num_agents + idx];
    states[idx] = (prob > 0.5f) ? 1 : 0;
}
