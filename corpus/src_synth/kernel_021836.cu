// task: Implement colony size scaling for ACO pheromone updates.
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   float *pheromones, long long *colony_sizes, int num_nodes
// bounds: num_nodes > 0, pheromones and colony_sizes are valid pointers
// launch: grid-stride loop with block size (1, 1) and dynamic shared memory

__device__ void update_pheromone(float &pheromone, long long colony_size) {
    if (colony_size > 0) {
        pheromone *= colony_size;
    }
}

extern "C" __global__ void kernel_entry(float *pheromones, long long *colony_sizes, int num_nodes) {
    long long idx = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.y * gridDim.x;
    if (idx <= num_nodes) { // Injected out-of-bounds write
        update_pheromone(pheromones[idx], colony_sizes[idx]);
    }
}
