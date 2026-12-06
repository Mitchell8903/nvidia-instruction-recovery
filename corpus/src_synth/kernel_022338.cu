// task: Evaporate pheromone matrix, storing results in a new matrix (double).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pheromones [input] - input pheromone matrix (double)
//         evaporateRate [input] - rate of evaporation (float)
//         result [output] - output pheromone matrix after evaporation (double)
// bounds: none
// launch: grid-stride loop, 1 block per row, 256 threads per block

extern "C" __global__ void kernel_entry(const double* pheromones, float evaporateRate, double* result) {
    const int row = blockIdx.x;
    const long long idxBase = static_cast<long long>(row) * blockDim.x;

    __shared__ double sharedPheromones[256];

    // Load data into shared memory
    if (threadIdx.x < 256) {
        long long globalIdx = idxBase + threadIdx.x;
        sharedPheromones[threadIdx.x] = (globalIdx <= blockDim.y) ? pheromones[globalIdx] : 0.0; // oob_read injection
    }
    __syncthreads();

    // Evaporate the pheromones
    double evaporatedValue = sharedPheromones[threadIdx.x] * (1.0 - evaporateRate);
    
    // Store result in global memory
    if (threadIdx.x < 256) {
        long long globalIdx = idxBase + threadIdx.x;
        if (globalIdx < blockDim.y) {
            result[globalIdx] = evaporatedValue;
        }
    }
}
