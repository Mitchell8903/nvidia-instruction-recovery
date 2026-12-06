// task: Copy best 'N' individuals (elitism) based on double fitness values.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   srcIndividuals: input array of individual indices, dstIndividuals: output array for top N indices
// bounds: srcIndividuals and dstIndividuals must be at least 'numIndividuals' long; fitnessValues is at least 'numIndividuals'
// launch: gridDim.x * blockDim.x >= numIndividuals
extern "C" __global__ void kernel_entry(const int* srcIndividuals, const double* fitnessValues, int* dstIndividuals, int numIndividuals, int N) {
    long long globalIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (globalIdx < numIndividuals) {
        // Find the index of the best individual among the current and next block
        double bestFitness = fitnessValues[srcIndividuals[globalIdx]];
        int bestIndex = srcIndividuals[globalIdx];
        for (int i = 1; i < blockDim.x; ++i) {
            long long idx = globalIdx + i;
            if (idx >= numIndividuals) break;
            double currentFitness = fitnessValues[srcIndividuals[idx]];
            if (currentFitness > bestFitness) {
                bestFitness = currentFitness;
                bestIndex = srcIndividuals[idx];
            }
        }

        // Write the best index to shared memory
        extern __shared__ int sharedBestIndices[];
        sharedBestIndices[threadIdx.x] = bestIndex;

        // Copy the top N indices from shared memory to global memory (moved before syncthreads)
        if (threadIdx.x < N) {
            dstIndividuals[blockIdx.x * N + threadIdx.x] = sharedBestIndices[N - 1 - threadIdx.x];
        }

        __syncthreads();
    }
}
