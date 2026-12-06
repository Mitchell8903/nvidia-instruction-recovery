// task: Process `int` agent migration event, updating `int3` agent position in a `global sparse grid`.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   int agent_id, short new_x, short new_y, int* positions, char* grid_mask
// bounds: 0 <= agent_id < grid_size, -grid_size/2 <= new_x/y < grid_size/2
// launch: each block processes one agent

__device__ void update_position(int agent_id, short new_x, short new_y, int* positions) {
    const int grid_size = 1024; // example grid size, adjust as needed
    const int position_offset = agent_id * 3;
    
    // Removed __syncthreads() here to introduce WAR race
    positions[position_offset] = (int)new_x + grid_size / 2;
    positions[position_offset + 1] = (int)new_y + grid_size / 2;
    positions[position_offset + 2] = agent_id; // store agent ID for later reference
    
    __syncthreads();
}

extern "C" __global__ void kernel_entry(int agent_id, short new_x, short new_y, int* positions) {
    update_position(agent_id, new_x, new_y, positions);
}
