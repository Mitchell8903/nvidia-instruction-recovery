// task: Evaluate fitness of float chromosomes, with results written to a sparse matrix.
// injection_type: raw_data_race

#include <cuda_runtime.h>

__device__ float evaluate_chromosome(float* chromosome, int size) {
    float fitness = 0.0f;
    for (int i = 0; i < size; ++i) {
        fitness += chromosome[i] * chromosome[i];
    }
    return fitness;
}

extern "C" __global__ void kernel_entry(float* chromosomes, float* results, int num_chromosomes, int chromosome_size) {
    long long global_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_idx < num_chromosomes) {
        float result = evaluate_chromosome(&chromosomes[global_idx * chromosome_size], chromosome_size);
        __syncthreads(); // Removed barrier to introduce race
        if (result != 0.0f) {
            results[global_idx] = 1.0f / result;
        } else {
            results[global_idx] = 0.0f;
        }
    }
}
