// task: Evaluate fitness of float chromosomes, where each gene contributes non-linearly.
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   float* chromosomes - input array of chromosomes
//         int* results     - output array to store fitness scores
// bounds: chromosomes has nChromosomes, each with nGenes elements
// launch: 1D grid, block size equals number of genes in a chromosome

extern "C" __global__ void kernel_entry(float* chromosomes, int* results) {
    int geneIndex = threadIdx.x;
    if (geneIndex >= blockDim.x) return;

    long long chromIndex = blockIdx.x * blockDim.x + threadIdx.x;
    float fitness = 0.0f;

    for (int i = 0; i < blockDim.x; ++i) {
        int index = chromIndex + i;
        float geneValue = chromosomes[index];
        // Non-linear contribution example: geneValue^3
        if (geneValue > 0.5f) {
            fitness += geneValue * geneValue * geneValue;
        }
    }

    results[blockIdx.x] = static_cast<int>(fitness);
}
