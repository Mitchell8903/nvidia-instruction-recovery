// task: ACS global pheromone update: best-of-iteration ant path (float).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pheromones: float pointer to shared pheromone array
//         best_path: float pointer to device global best path length
// bounds: pheromones is a 1D array of size num_nodes * num_nodes
// launch: blockDim.x = num_nodes, gridDim.x = 1

__device__ void update_pheromone(float& pheromone, float delta) {
    pheromone += delta;
}

extern "C" __global__ void kernel_entry(float* shared_pheromones, float* global_best_path, int num_nodes) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < num_nodes * num_nodes) {
        float& pheromone = shared_pheromones[idx];
        update_pheromone(pheromone, 0.1f); // Example delta value

        if (idx % num_nodes == 0 && idx != 0) { // Update global best path
            if (threadIdx.x < num_nodes - 1) {
                __syncthreads();
            }
            *global_best_path = min(*global_best_path, pheromone);
        }
    }

    __syncthreads(); // Ensure all updates are done before exiting
}
