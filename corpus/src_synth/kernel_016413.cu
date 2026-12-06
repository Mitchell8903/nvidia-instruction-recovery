// task: Identify and flag agents exhibiting specific emergent behavior (int)
// injection_type: waw_data_race

// args:   agent_positions: float* - Pointer to array of agent positions
// bounds: None
// launch: Each thread processes one agent

extern "C" __global__ void kernel_entry(float* agent_positions, int num_agents) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= num_agents) return;

    // Example emergent behavior: Agents closer than 10 units are flagged
    float* position = &agent_positions[idx * 2];
    float x = position[0];
    float y = position[1];

    for (int j = idx + 1; j < num_agents; ++j) {
        float* other_position = &agent_positions[j * 2];
        float dx = other_position[0] - x;
        float dy = other_position[1] - y;

        if (dx * dx + dy * dy < 100.0f) { // Squared distance to avoid sqrt
            agent_positions[idx] = 1; // Flag the agent
            return; // Exit early after flagging
        }
    }

    agent_positions[idx] = 0; // No emergent behavior detected
}
