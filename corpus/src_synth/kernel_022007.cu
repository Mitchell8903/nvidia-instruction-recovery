// task: Apply a specific crossover operator to int individuals, handling gene dependencies.
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* individuals, int nIndividuals, int nGenes, int* crossoverPoints) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nIndividuals) return;

    for (int i = 1; i < nGenes; ++i) {
        if (crossoverPoints[i] == 0) continue;

        const int parent1 = individuals[idx];
        const int parent2 = individuals[idx + nIndividuals];

        if ((parent1 >> (nGenes - i)) & 1 != (parent2 >> (nGenes - i)) & 1) {
            int mask = 0;
            for (int j = 0; j < i; ++j) {
                mask |= (1 << (nGenes - j - 1));
            }
            individuals[idx] = parent1 ^ mask; // Injected WAW race
            individuals[idx + nIndividuals] = parent2 ^ mask; // Injected WAW race
        }
    }
}
