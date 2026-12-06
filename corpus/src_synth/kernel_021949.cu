// task: Apply a gene-specific uniform mutation to a double population.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   popSize (int) - size of the population,
//         geneIdx (int) - index of the gene to mutate,
//         mutationRate (float) - rate of mutation for each bit,
//         population (double*) - input and output population array
// bounds: 0 <= geneIdx < sizeof(double) * 8, 0.0 <= mutationRate <= 1.0, popSize > 0
// launch: grid-stride loop

extern "C" __global__ void kernel_entry(int popSize, int geneIdx, float mutationRate, double* population) {
    const long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= popSize) return;

    const long long geneOffset = (long long)geneIdx * sizeof(double);
    double* individual = &population[idx];
    unsigned char* bytePtr = reinterpret_cast<unsigned char*>(individual);

    for (int bit = 0; bit < sizeof(double); ++bit) {
        if ((idx ^ bit) % blockDim.x == threadIdx.x) {
            unsigned char& b = bytePtr[geneOffset / sizeof(unsigned char) + bit];
            float r = __sinf(static_cast<float>(idx * bit));
            if (r > mutationRate) {
                b ^= 1 << (bit % 8);
            }
        }
    }

    // Removed the synchronization barrier
}
