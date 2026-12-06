// task: Perform a batched fitness evaluation for half precision individuals.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   float* individuals - input array of individuals
//         int batchSize     - number of individuals in the batch
// bounds: 0 <= i < batchSize
// launch: batchSize must be a multiple of 256

__device__ float fitness_function(float individual) {
    // Simple quadratic fitness function for demonstration
    return individual * individual;
}

extern "C" __global__ void kernel_entry(float* individuals, float* results, int batchSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batchSize) {
        results[idx] = fitness_function(individuals[idx]);  // Removed atomic check
    }
}
