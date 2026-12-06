// task: Update agent behavior based on environmental cues (int)
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* agents, int* environment, int num_agents) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_agents) return;

    // Read agent and environment data
    int agent_state = agents[idx];
    int env_cue = environment[agent_state];

    // Swap the order of read and write to introduce a WAR race
    agents[idx] = env_cue; // Write first

    // Update agent state based on environmental cue (should be after the write)
    // agents[idx] = env_cue;
}
