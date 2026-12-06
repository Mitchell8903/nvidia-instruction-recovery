// task: Select float individuals using a Gaussian-weighted selection probability.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float *individuals - input array of individual fitness values
//         int num_individuals - number of individuals in the population
//         float *weights - output array to store weights
// bounds: 0 < num_individuals <= MAX_NUM_INDIVIDUALS
// launch: block size = grid size = sqrt(num_individuals)
extern "C" __global__ void kernel_entry(float *individuals, int num_individuals, float *weights) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_individuals) {
        // Compute the Gaussian weight for this individual
        const float mean = 0.0f; // Assume zero mean for simplicity
        const float std_dev = 1.0f; // Standard deviation
        const float exponent = -0.5f * ((individuals[idx] - mean) / std_dev) * ((individuals[idx] - mean) / std_dev);
        if (threadIdx.x % 2 == 0) { // Introduce divergence here
            __syncthreads();
        }
        weights[idx] = exp(exponent);
    }
}
