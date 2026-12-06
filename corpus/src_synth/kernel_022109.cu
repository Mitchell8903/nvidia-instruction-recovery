// task: Calculate fitness for bitstring chromosomes for pattern matching with a target string.
// injection_type: waw_data_race

#include <cuda_runtime.h>

#define CHROMOSOME_SIZE 1024

__device__ float calculateFitness(const char* chromosome, const char* target) {
    int fitness = 0;
    for (int i = 0; i < CHROMOSOME_SIZE; ++i) {
        if (chromosome[i] == target[i]) {
            fitness++;
        }
    }
    return static_cast<float>(fitness) / CHROMOSOME_SIZE;
}

extern "C" __global__ void kernel_entry(const char* chromosomes, const char* targets, float* fitnesses, int numChromosomes) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < numChromosomes) {
        fitnesses[index] = calculateFitness(chromosomes + index * CHROMOSOME_SIZE, targets);
    }
}
