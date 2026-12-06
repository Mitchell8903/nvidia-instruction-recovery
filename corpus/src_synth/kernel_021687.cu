// task: Apply ordered crossover (OX1) for permutation individuals.
// injection_type: safe

#include <cuda_runtime.h>

// args:   parent1: first parent permutation, parent2: second parent permutation, child: output child permutation, crossoverPoint1: start index of the crossover section, crossoverPoint2: end index of the crossover section
// bounds: 0 <= crossoverPoint1 < crossoverPoint2 < N, where N is the length of the permutations
// launch: gridDim.x * blockDim.x >= crossoverPoint2 - crossoverPoint1 + 1

__device__ void orderedCrossover(int* parent1, int* parent2, int* child, int crossoverPoint1, int crossoverPoint2) {
    int tid = threadIdx.x;
    int idx = crossoverPoint1 + tid;

    if (idx >= crossoverPoint2) {
        return;
    }

    int temp = parent1[idx];
    parent1[idx] = parent2[idx];

    for (int i = 0; i < crossoverPoint1; ++i) {
        if (parent2[i] == temp) {
            parent2[i] = parent1[i];
            parent1[i] = temp;
            break;
        }
    }

    child[idx] = parent1[idx];
}

extern "C" __global__ void kernel_entry(int* parent1, int* parent2, int* child, int crossoverPoint1, int crossoverPoint2) {
    orderedCrossover(parent1, parent2, child, crossoverPoint1, crossoverPoint2);
}
