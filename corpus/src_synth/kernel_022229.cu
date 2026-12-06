// task: N-point crossover on int chromosomes, where N is determined dynamically.
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   d_chromos1 - output chromosome 1 after crossover
//         d_chromos2 - output chromosome 2 after crossover
//         d_parents1 - first parent chromosomes
//         d_parents2 - second parent chromosomes
//         d_crossoverPoints - array of crossover points (sorted in increasing order)
// bounds: N is the number of parents, M is the length of each chromosome, crossoverPoints are within [0, M-1]
// launch: grid-stride loop over all crossover points and all pairs of parents

extern "C" __global__ void kernel_entry(int* d_chromos1, int* d_chromos2, const int* d_parents1, const int* d_parents2, const int* d_crossoverPoints, int N, int M, int numCrossoverPoints) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= numCrossoverPoints * N * (N - 1) / 2) return;

    const int crossoverIndex = tid / (N * (N - 1) / 2);
    const int parentPairIndex = tid % (N * (N - 1) / 2);
    const int parent1Index = parentPairIndex / (N - 1);
    const int parent2Index = parentPairIndex % (N - 1);

    const int* parent1 = d_parents1 + parent1Index * M;
    const int* parent2 = d_parents2 + parent2Index * M;
    int* chromos1 = d_chromos1 + parent1Index * M;
    int* chromos2 = d_chromos2 + parent2Index * M;

    const int* crossoverPoint = d_crossoverPoints + crossoverIndex;

    for (int i = 0; i <= M; ++i) { // OOB read introduced here
        if (i >= crossoverPoint[0] && i < crossoverPoint[1]) {
            chromos1[i] = parent2[i];
            chromos2[i] = parent1[i];
        }
    }

    __syncthreads();
}
