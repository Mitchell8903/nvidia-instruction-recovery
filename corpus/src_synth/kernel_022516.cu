// task: Compute pheromone delta contributions for a batch of ants in a single kernel (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   src_ants: source ant positions, dst_ants: destination ant positions, dist_matrix: distance matrix, pheromones: pheromone contributions
// bounds: src_ants and dst_ants have the same dimensions; dist_matrix is square with size equal to the number of ants; pheromones has the same shape as dist_matrix
// launch: grid-stride loop over ants

extern "C" __global__ void kernel_entry(float* src_ants, float* dst_ants, float* dist_matrix, float* pheromones) {
    long long ant_id = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_ants = gridDim.x * blockDim.x;

    if (ant_id >= num_ants) return;

    __shared__ float shared_dist[16];
    int tid = threadIdx.x % 16;
    int bid = threadIdx.x / 16;

    shared_dist[tid] = dist_matrix[ant_id * num_ants + ant_id]; // Distance from ant to itself is zero
    __syncthreads();

    if (tid < 15) {
        shared_dist[bid + 16] = dist_matrix[ant_id * num_ants + bid + 16];
    }
    __syncthreads();

    for (int i = 2; i < 17; ++i) {
        if (tid < num_ants / i) {
            shared_dist[tid * i + bid] = dist_matrix[ant_id * num_ants + tid * i + bid]; // Out-of-bounds read here
        }
        __syncthreads();
    }

    float pheromone_delta = 0.0f;
    for (int j = 0; j < num_ants; ++j) {
        if (j != ant_id) {
            pheromone_delta += 1.0f / shared_dist[j];
        }
    }

    pheromones[ant_id * num_ants + ant_id] = pheromone_delta;
}
