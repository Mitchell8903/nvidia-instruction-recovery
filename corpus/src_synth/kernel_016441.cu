// task: Find nearest neighbor agent for a specific subset of agents (double)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   d_agents: input array of agent positions (double)
//         n_agents: number of agents in the array
//         d_subset: input array of indices for the subset of agents to consider
//         n_subset: number of agents in the subset
//         d_distances: output array to store distances from each subset agent to its nearest neighbor
// bounds: n_agents >= 1, n_subset <= n_agents
// launch: at least n_subset blocks with one thread per block

__device__ double distance(double x1, double y1, double z1, double x2, double y2, double z2) {
    return sqrt((x2 - x1) * (x2 - x1) + (y2 - y1) * (y2 - y1) + (z2 - z1) * (z2 - z1));
}

extern "C" __global__ void kernel_entry(const double* d_agents, int n_agents, const int* d_subset, int n_subset, double* d_distances) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_subset) return;

    long long i_agent = d_subset[idx];
    double min_distance = INFINITY;
    for (int j = 0; j < n_agents; ++j) {
        if (i_agent == j) continue;
        double dx = d_agents[3 * i_agent] - d_agents[3 * j];
        double dy = d_agents[3 * i_agent + 1] - d_agents[3 * j + 1];
        double dz = d_agents[3 * i_agent + 2] - d_agents[3 * j + 2];
        double dist = sqrt(dx * dx + dy * dy + dz * dz);
        if (dist < min_distance) {
            min_distance = dist;
        }
    }
    // Remove this __syncthreads()
    d_distances[idx] = min_distance;
}
