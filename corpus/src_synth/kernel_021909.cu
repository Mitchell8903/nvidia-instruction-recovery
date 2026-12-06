// task: Perform multi-objective selection and crowding distance calculation in a fused float kernel.
// injection_type: safe

#include <cuda_runtime.h>

// args:   population[popSize * objectiveCount] - array of objectives for each individual in the population
//        frontIndices[frontSize] - indices of individuals in the current front
//        crowdingDistances[crowdingDistSize] - array to store the crowding distances
// bounds: popSize > 0, objectiveCount > 1, frontSize <= popSize, crowdingDistSize >= frontSize * (objectiveCount - 1)
// launch: grid-stride loop over fronts; each thread handles one individual's distance calculation

__device__ float calculateCrowdingDistance(const float* objectives, int objectiveCount) {
    float total = 0.0f;
    for (int i = 1; i < objectiveCount - 1; ++i) {
        float diffMax = objectives[i + 1] - objectives[i];
        float diffMin = objectives[i] - objectives[i - 1];
        total += fmax(diffMax, diffMin);
    }
    return total;
}

extern "C" __global__ void kernel_entry(float* population, int* frontIndices, float* crowdingDistances, int popSize, int objectiveCount, int frontSize) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= frontSize) return;

    const int baseIndex = frontIndices[idx];
    const float* individualObjectives = population + baseIndex * objectiveCount;
    crowdingDistances[idx] = calculateCrowdingDistance(individualObjectives, objectiveCount);
}
