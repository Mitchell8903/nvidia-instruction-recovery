// task: Pheromone trail update for ant colony system (ACS) with local pheromone deposit
// injection_type: divergent_thread

// args:   pheromones[0]: float* - Pheromone trail array
//         delta_pheromones[1]: const float* - Change in pheromone values
//         n_ants[2]: int - Number of ants
//         n_nodes[3]: int - Number of nodes
// bounds: 0 <= ant_id < n_ants
//         0 <= node_id < n_nodes
// launch: block_size should be >= 1

extern "C" __global__ void kernel_entry(float* pheromones, const float* delta_pheromones, int n_ants, int n_nodes) {
    long long ant_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (ant_id >= n_ants) return;

    for (long long node_id = 0; node_id < n_nodes; ++node_id) {
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }
        pheromones[ant_id * n_nodes + node_id] += delta_pheromones[ant_id * n_nodes + node_id];
    }
}
