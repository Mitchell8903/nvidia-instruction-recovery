// task: Evaluate fitness of int chromosomes, storing the fitness score in a separate array.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   chromosomeData - pointer to input chromosomes (int[])
//         fitnessScores - pointer to output fitness scores (float[])
//         numChromosomes - number of chromosomes to evaluate (int)
//         chromosomeLength - length of each chromosome (int)
// bounds: chromosomeData is not null, fitnessScores is not null
// launch: grid-stride loop over chromosomes

extern "C" __global__ void kernel_entry(const int* chromosomeData, float* fitnessScores, int numChromosomes, int chromosomeLength) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(numChromosomes)) return;

    // Example fitness function: sum of squares
    float fitness = 0.0f;
    for (int i = 0; i < chromosomeLength; ++i) {
        int gene = chromosomeData[idx * chromosomeLength + i];
        fitness += static_cast<float>(gene * gene);
    }

    if (threadIdx.x % 2 == 0) { __syncthreads(); }
    fitnessScores[idx] = fitness;
}
