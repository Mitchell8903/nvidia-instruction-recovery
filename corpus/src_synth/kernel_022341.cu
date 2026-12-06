// task: Accumulate pheromone depositions from all ants using atomic adds (float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   pheromoneDepositions: [float*] pointer to array of pheromone deposition values
// bounds: gridDim.x * blockDim.x ants, each writing to a unique index in pheromoneDepositions
// launch: one block per ant, one thread per ant

extern "C" __global__ void kernel_entry(float* pheromoneDepositions) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bounds check removed to introduce OOB read vulnerability
    // if (index >= gridDim.x * blockDim.x) {
    //     return;
    // }

    // Atomic add for pheromone deposition
    atomicAdd(&pheromoneDepositions[index], 1.0f);
}
