// task: Initialize double population, ensuring all genes in a chromosome sum to 1.0.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   double* population - input/output array of chromosomes (each chromosome is a gene vector)
// bounds: population size is divisible by block size; each chromosome has equal length
// launch: threads per block should match the number of genes in a chromosome

extern "C" __global__ void kernel_entry(double* population, int num_chromosomes, int chromosome_length) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < num_chromosomes * chromosome_length) {
        double sum = 0.0;
        for (int i = 0; i < chromosome_length; ++i) {
            sum += population[idx + i];
        }
        __syncthreads(); // <-- Moved inside the if block
        if (threadIdx.x < blockDim.x / 2) { // <-- Condition depends on threadIdx.x
            for (int i = 0; i < chromosome_length; ++i) {
                population[idx + i] /= sum;
            }
        }
    }
}
