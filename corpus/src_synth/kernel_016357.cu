// task: Calculate path for agents avoiding obstacles (float, RRT)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* agents, float* obstacles, int* path, int num_agents, int num_obstacles) {
    int agent_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_id >= num_agents) return;

    // Initialize path for the agent
    path[agent_id] = -1; // No path found initially

    // Agent position and radius (simplified for demonstration)
    float agent_pos_x = agents[agent_id * 3];
    float agent_pos_y = agents[agent_id * 3 + 1];
    float agent_radius = agents[agent_id * 3 + 2];

    // Simple RRT logic: check if the agent avoids obstacles
    for (int obstacle_id = 0; obstacle_id < num_obstacles; ++obstacle_id) {
        float obstacle_pos_x = obstacles[obstacle_id * 3];
        float obstacle_pos_y = obstacles[obstacle_id * 3 + 1];
        float obstacle_radius = obstacles[obstacle_id * 3 + 2];

        // Distance between agent and obstacle
        float dx = agent_pos_x - obstacle_pos_x;
        float dy = agent_pos_y - obstacle_pos_y;
        float distance = sqrtf(dx * dx + dy * dy);

        // Check for collision
        if (distance < (agent_radius + obstacle_radius)) {
            return; // Agent cannot proceed due to collision with obstacle
        }
    }

    // If no obstacles, set path for the agent
    path[agent_id] = 0; // Path is clear

    // Introduce WAW data race vulnerability
    if (threadIdx.x == 0) {
        path[agent_id] = -2; // Non-deterministic value due to lack of coordination
    }
}
