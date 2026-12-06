// task: Calculate resource availability for agents in a cell (double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   agents: pointer to array of agent resources (double), n_agents: number of agents, cell_resources: pointer to array of cell resources (double), n_cells: number of cells, agent_cell_assignment: pointer to array of agent-to-cell assignments (int)
// bounds: 0 <= i < n_agents implies 0 <= agent_cell_assignment[i] < n_cells
// launch: gridDim.x * blockDim.x >= n_agents

extern "C" __global__ void kernel_entry(double* agents, int n_agents, double* cell_resources, int n_cells, int* agent_cell_assignment) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_agents) return;

    int cell_id = agent_cell_assignment[idx];
    if (cell_id < 0 || cell_id >= n_cells) return; // Bounds check

    double required_resources = agents[idx];
    double available_resources = cell_resources[cell_id];

    if (required_resources <= available_resources) {
        atomicAdd(&cell_resources[cell_id], -required_resources);
    }
}
