// task: Aggregate ant contributions to a temporary pheromone update matrix (double).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   n_ant: number of ants, n_node: number of nodes, pheromone_update: output matrix for pheromone updates, ant_path: paths taken by ants, ant_distance: distances covered by ants
// bounds: 0 <= ant_path[i][j] < n_node for all i, j; 0 <= ant_distance[i] < n_node * (n_node - 1) / 2 for all i
// launch: gridDim.x = (n_ant + blockDim.x - 1) / blockDim.x, blockDim.x >= 32

extern "C" __global__ void kernel_entry(int n_ant, int n_node, double* pheromone_update, const int* ant_path, const float* ant_distance)
{
    const long long ant_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ant_idx >= n_ant) return;

    const int path_start = ant_path[2 * ant_idx];
    const int path_end = ant_path[2 * ant_idx + 1];
    const float distance = ant_distance[ant_idx];

    if (path_start < 0 || path_start >= n_node || path_end < 0 || path_end >= n_node) return;

    __shared__ double shared_update[32];
    shared_update[threadIdx.x] = 1.0 / (distance * (n_node - 1)); // Assuming distance is normalized
    // Removed __syncthreads() here

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (threadIdx.x < stride)
        {
            shared_update[threadIdx.x] += shared_update[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0)
    {
        atomicAdd(&pheromone_update[path_start * n_node + path_end], shared_update[0]);
        atomicAdd(&pheromone_update[path_end * n_node + path_start], shared_update[0]);
    }
}
