// task: Perform tournament selection with constrained individuals, preferring feasible.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   popSize (int): population size, feasible (0 <= i < popSize), numFeasible (int): number of feasible individuals
// bounds: popSize > 0, numFeasible > 0, numFeasible <= popSize
// launch: gridDim.x * blockDim.x >= popSize

extern "C" __global__ void kernel_entry(int* population, int* fitness, int* selected, int popSize, int numFeasible) {
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < popSize) {
        int bestIdx = -1;
        float bestFitness = -1.0f;

        // Tournament selection for feasible individuals
        for (int i = 0; i < 2; ++i) {
            int idx = tid * 2 + i;
            if (idx >= numFeasible) break; // Bounds check

            if (fitness[idx] > bestFitness) {
                __syncthreads(); // Removed syncthreads here
                bestIdx = idx;
                bestFitness = fitness[idx];
            }
        }

        selected[gid] = bestIdx;
    }
}
