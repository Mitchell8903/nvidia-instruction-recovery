// task: Update agents using a hierarchical spatial partition (double, pre-built)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   agents: Array of agent data, each agent has a position (x, y)
// bounds: Agents are within the grid bounds defined by gridWidth and gridHeight
// launch: gridDim.x * blockDim.x should be at least the number of agents

extern "C" __global__ void kernel_entry(double* agents, int numAgents, double* gridBounds) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numAgents) return;

    // Bounds check
    if (idx < 0 || idx >= numAgents) return;

    // Calculate agent position in the grid
    double x = agents[idx * 2];
    double y = agents[idx * 2 + 1];

    // Update agent based on hierarchical spatial partitioning
    // Example: Check if agent is within a specific region of interest
    if (x > gridBounds[0] && x < gridBounds[1] && y > gridBounds[2] && y < gridBounds[3]) {
        // Update agent position or other properties
        agents[idx * 2 + numAgents] = x + 0.1; // Example out-of-bounds write
    }
}
