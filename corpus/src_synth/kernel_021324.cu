// task: Deposit float pheromone trails based on ant tour quality (tau = tau + delta_tau)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   trail_ptr: pointer to float array for pheromone trails, delta_taus: array of float changes in trail quality, num_ants: number of ants, num_nodes: number of nodes in tour
// bounds: num_ants and num_nodes are positive integers
// launch: grid size (num_ants), block size (1)

extern "C" __global__ void kernel_entry(float* trail_ptr, const float* delta_taus, int num_ants, int num_nodes) {
    int ant_idx = blockIdx.x;
    if (ant_idx >= num_ants) return;

    for (int node_idx = 0; node_idx < num_nodes - 1; ++node_idx) {
        long long trail_index = static_cast<long long>(ant_idx) * (num_nodes - 1) + node_idx;
        if (trail_index >= num_ants * (num_nodes - 1)) break;

        __shared__ float local_delta_tau[64];
        local_delta_tau[threadIdx.x] = delta_taus[trail_index];
        // Introduce barrier divergence
        if (threadIdx.x < 32) {
            __syncthreads();
        }

        int idx = threadIdx.x;
        while (idx < num_nodes - 1) {
            long long update_index = static_cast<long long>(ant_idx) * (num_nodes - 1) + idx;
            if (update_index >= num_ants * (num_nodes - 1)) break;

            trail_ptr[update_index] += local_delta_tau[idx];
            __syncthreads();
            idx += blockDim.x;
        }
    }
}
