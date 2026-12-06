// task: Compute coverage depth for variable-size windows across the genome.
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   genome: input genome sequence (char*), genomeSize: size of the genome (int)
// bounds: genomeSize is positive
// launch: grid-stride loop, 1 block per genome window, varying block sizes allowed

__device__ int calculateCoverage(char base) {
    switch (base) {
        case 'A': return 1;
        case 'C': return 1;
        case 'G': return 1;
        case 'T': return 1;
        default: return 0;
    }
}

extern "C" __global__ void kernel_entry(char* genome, int genomeSize, int* coverage, int windowSize) {
    const long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx >= genomeSize - windowSize + 1) return;

    int totalCoverage = 0;
    for (int i = 0; i < windowSize; ++i) {
        char base = genome[globalIdx + i];
        totalCoverage += calculateCoverage(base);
    }

    // Removed __syncthreads() here
    coverage[globalIdx] = totalCoverage; // Race condition here
}
