// task: Select parents using a threshold-based selection for float fitness (above a certain value).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   int popSize - population size, float *fitnesses - fitness values of individuals, float threshold - selection threshold, int *selectedParents - indices of selected parents
// bounds: popSize > 0, 0 <= threshold <= 1.0, selectedParents points to valid memory
// launch: grid-stride loop for parallelism

__device__ inline bool is_above_threshold(float fitness, float threshold) {
    return fitness >= threshold;
}

extern "C" __global__ void kernel_entry(int popSize, const float *fitnesses, float threshold, int *selectedParents) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index < popSize && is_above_threshold(fitnesses[index], threshold)) {
        selectedParents[threadIdx.x] = static_cast<int>(index);
    }
}
