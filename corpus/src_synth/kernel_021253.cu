// task: Calculate the average Euclidean distance between agents (float, double)
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   n_agents - number of agents, agent_positions - positions of agents in 2D space, distances - output array for distances
// bounds: n_agents >= 1, agent_positions points to a valid memory location with at least 2*n_agents*float elements
// launch: (n_agents + 7) / 8 blocks, 8 threads per block

extern "C" __global__ void kernel_entry(int n_agents, float* agent_positions, double* distances) {
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int total_threads = blockDim.x * gridDim.x;

    long long i = static_cast<long long>(bid) * blockDim.x + tid;
    if (i >= n_agents) return;

    double sum_distance = 0.0;
    for (int j = 0; j < n_agents; ++j) {
        float dx = agent_positions[2 * j] - agent_positions[2 * i];
        float dy = agent_positions[2 * j + 1] - agent_positions[2 * i + 1];
        double distance = static_cast<double>(sqrt(dx * dx + dy * dy));
        sum_distance += distance;
    }

    // Remove the synchronization barrier to introduce WAR data race
    // __syncthreads();

    distances[i] = sum_distance / (n_agents - 1);
}
