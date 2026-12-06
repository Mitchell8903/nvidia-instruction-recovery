// task: Accumulate pheromone updates for multiple ants in a block-local buffer (double).
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   pheromones: double pointer to ant pheromones, updates: double pointer to pheromone updates
// bounds: gridDim.x * blockDim.x ants, each ant writes to its own slot in pheromones and updates
// launch: 1D block of threads per ant
extern "C" __global__ void kernel_entry(double* pheromones, double* updates) {
    long long ant_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (ant_idx < gridDim.x * blockDim.x) {
        // Bounds check for shared memory access is not necessary as each thread writes to a unique slot
        __shared__ double shared_updates[256];
        shared_updates[threadIdx.x] = updates[ant_idx];
        
        if (threadIdx.x % 2 == 0) {
            __syncthreads();
        }

        pheromones[ant_idx] += shared_updates[threadIdx.x];
    }
}
