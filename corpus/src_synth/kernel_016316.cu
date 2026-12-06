// task: Update agents using a hashed grid spatial partition (double)
// injection_type: safe

#include <cuda_runtime.h>

// args:   d_agents: array of agents with position and velocity, n_agents: number of agents, d_hashed_grid: hash table for agent positions
// bounds: n_agents > 0, hashed grid bounds assumed to be large enough to contain all agents
// launch: (n_agents + block_size - 1) / block_size blocks

extern "C" __global__ void kernel_entry(double* d_agents, int n_agents, double* d_hashed_grid) {
    const int agent_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (agent_id >= n_agents) return;

    // Retrieve agent position
    double x = d_agents[agent_id * 2];
    double y = d_agents[agent_id * 2 + 1];

    // Compute hashed grid indices
    int hash_x = static_cast<int>(x);
    int hash_y = static_cast<int>(y);

    // Bounds check for hashed grid access
    const int grid_size = 1024; // Example grid size, adjust as needed
    if (hash_x < 0 || hash_x >= grid_size || hash_y < 0 || hash_y >= grid_size) return;

    // Get neighboring cells in the grid
    int cell_index = hash_y * grid_size + hash_x;
    double* cell_agents = &d_hashed_grid[cell_index * 2];

    // Update agent velocity based on interactions with other agents in the same cell
    for (int i = 0; i < 2 * grid_size; i += 2) {
        double neighbor_x = cell_agents[i];
        double neighbor_y = cell_agents[i + 1];
        if (neighbor_x != x || neighbor_y != y) {
            // Apply interaction logic (e.g., collision detection, steering)
            double dx = neighbor_x - x;
            double dy = neighbor_y - y;
            double distance = sqrt(dx * dx + dy * dy);
            if (distance < 1.0) { // Example condition for interaction
                // Update velocity based on interaction
                d_agents[agent_id * 2] += dx / distance * 0.1; // Example update logic
                d_agents[agent_id * 2 + 1] += dy / distance * 0.1;
            }
        }
    }

    // Store updated agent position back to global memory
    d_hashed_grid[cell_index * 2] = x;
    d_hashed_grid[cell_index * 2 + 1] = y;
}
