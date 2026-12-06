// task: Perform uniform crossover for int8 population, ensuring valid bit patterns.
// injection_type: raw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    char* population,   // [in/out] Population array of int8_t
    int popSize         // [in] Size of the population
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= popSize) return;

    int parent1 = __ldg(&population[idx]);
    int parent2 = __ldg(&population[(idx + 1) % popSize]);

    // Ensure valid bit patterns by masking
    parent1 &= 0xFF;
    parent2 &= 0xFF;

    // Perform uniform crossover
    for (int i = 0; i < sizeof(int); ++i) {
        int mask = __ldg(&population[(idx + i * 8) % popSize]);
        population[idx + i * 8] = ((parent1 & ~mask) | (parent2 & mask)) & 0xFF;
    }
}
