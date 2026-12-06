// task: MMAS pheromone update: deposit only on globally best path (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pheromone_map (float*): pointer to the pheromone map array
//         path_indices (int*): pointer to the indices of the path
//         num_nodes (int): number of nodes in the graph
// bounds: 0 <= index < num_nodes
// launch: grid stride loop, one thread per node

__device__ float get_pheromone(const float* pheromone_map, int index) {
    return pheromone_map[index];
}

__device__ void set_pheromone(float* pheromone_map, int index, float value) {
    pheromone_map[index] = value;
}

extern "C" __global__ void kernel_entry(float* pheromone_map, const int* path_indices, int num_nodes) {
    const int thread_id = blockIdx.x * blockDim.x + threadIdx.x;

    if (thread_id < num_nodes) {
        float best_pheromone = get_pheromone(pheromone_map, path_indices[0]);
        for (int i = 1; i < num_nodes; ++i) {
            float current_pheromone = get_pheromone(pheromone_map, path_indices[i]);
            if (current_pheromone > best_pheromone) {
                best_pheromone = current_pheromone;
            }
        }

        if (thread_id % 2 == 0) { // Divergent thread
            __syncthreads();
        }

        set_pheromone(pheromone_map, thread_id, best_pheromone);
    }
}
