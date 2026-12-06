// task: Replacement strategy: Adaptive replacement rate based on population diversity (int).
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(int* population, int populationSize, int* diversity, float mutationRate, float* newMutationRates) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= populationSize) return;

    // Ensure bounds are checked
    long long globalIdx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;

    __shared__ int sharedDiversity[256];
    sharedDiversity[threadIdx.x] = diversity[idx];
    __syncthreads();

    if (threadIdx.x == 0) {
        float avgDiversity = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            avgDiversity += static_cast<float>(sharedDiversity[i]);
        }
        avgDiversity /= blockDim.x;

        // Adaptive mutation rate based on average diversity
        newMutationRates[idx] = mutationRate * (avgDiversity / 100.0f);
    }

    __syncthreads();
}
