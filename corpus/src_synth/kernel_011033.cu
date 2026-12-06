// task: Monte Carlo simulation for longevity risk (float, mortality table projections, atomic updates)
// injection_type: oob_read

// args:   d_mortalityTable: Pointer to the mortality table data, n_years: Number of years in the simulation, num_samples: Total number of Monte Carlo samples, seed: Seed for random number generation
// bounds: n_years > 0, num_samples > 0, seed is a valid integer
// launch: grid size (n_years + 256 - 1) / 256, block size 256

#include <cuda_runtime.h>

__device__ float calculateMortalityRisk(float* mortalityTable, int yearIndex, unsigned int* randomSeed) {
    // Simplified example: constant mortality rate
    return mortalityTable[yearIndex];
}

extern "C" __global__ void kernel_entry(float* d_mortalityTable, int n_years, int num_samples, unsigned int* d_randomSeeds, float* d_results) {
    int threadId = blockIdx.x * blockDim.x + threadIdx.x;
    if (threadId >= num_samples) return;

    unsigned int* randomSeed = &d_randomSeeds[threadId];
    float longevity = 0.0f;
    for (int year = 0; year <= n_years; ++year) { // Change this line
        float mortalityRisk = calculateMortalityRisk(d_mortalityTable, year, randomSeed); // Shift read index by +1
        // Simplified: use a dummy survival probability
        if (__ldg(randomSeed) % 100 > mortalityRisk * 100) {
            longevity += 1.0f;
        }
    }

    d_results[threadId] = longevity;
}
