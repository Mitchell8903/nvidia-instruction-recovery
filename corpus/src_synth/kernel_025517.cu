// task: Update feature likelihood counts using atomic operations (int)
// injection_type: waw_data_race

#include <cuda_runtime.h>

__device__ void updateLikelihoods(int* likelihoodCounts, int* featureIndices, int numFeatures) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < numFeatures; i += blockDim.x * gridDim.x) {
        likelihoodCounts[featureIndices[i]] = 1; // WAW data race vulnerability
    }
}

extern "C" __global__ void kernel_entry(int* likelihoodCounts, int* featureIndices, int numFeatures) {
    updateLikelihoods(likelihoodCounts, featureIndices, numFeatures);
}
