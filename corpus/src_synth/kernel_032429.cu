// task: Genotype likelihood calculation (double, thread-per-genotype)
// injection_type: waw_data_race

#include <cuda_runtime.h>

// args:   genotypes: double* - Input genotype data in double precision
//         likelihoods: double* - Output likelihoods array
//         numGenotypes: int - Number of genotypes to process
// bounds: numGenotypes > 0
// launch: threads per block = numGenotypes, blocks per grid = 1

__device__ __forceinline__ void calculateLikelihood(double genotype, double* likelihoods) {
    // Example likelihood calculation (replace with actual logic)
    likelihoods[0] = genotype * 2.0;  // Remove if guard
    likelihoods[1] = genotype * 3.0;  // Remove if guard
}

extern "C" __global__ void kernel_entry(double* genotypes, double* likelihoods, int numGenotypes) {
    // Thread index
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    calculateLikelihood(genotypes[tid], &likelihoods[tid]);  // Remove if guard
}
