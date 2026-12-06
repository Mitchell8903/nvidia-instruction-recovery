// task: Select parents from a population stored with `__ldg` for read-only access.
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   population: input array of individuals, each individual is a vector of floats
// bounds: population size is positive, each individual has the same number of genes
// launch: grid size = 1, block size = population size
extern "C" __global__ void kernel_entry(float* population, int gene_count) {
    int idx = threadIdx.x;
    float* individual = population + static_cast<long long>(idx) * gene_count;
    // WAW data race vulnerability injection: remove atomicAdd and replace with a plain write
    individual[0] = idx;  // Each thread writes to the same address without coordination
}
