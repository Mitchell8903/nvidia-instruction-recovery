// task: Apply a specific normalization to float fitness values.
// injection_type: war_data_race

#include <cuda_runtime.h>

// args:   fitnessValues - pointer to array of fitness values to normalize
// bounds: N > 0, fitnessValues points to an array of at least N elements
// launch: grid-stride loop over all N elements

__device__ float minFitness(float* arr, int n) {
    float minVal = arr[0];
    for (int i = 1; i < n; ++i) {
        if (arr[i] < minVal) {
            minVal = arr[i];
        }
    }
    return minVal;
}

__device__ float maxFitness(float* arr, int n) {
    float maxVal = arr[0];
    for (int i = 1; i < n; ++i) {
        if (arr[i] > maxVal) {
            maxVal = arr[i];
        }
    }
    return maxVal;
}

extern "C" __global__ void kernel_entry(float* fitnessValues, float* normalizedValues, int N) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (idx >= N) {
        return;
    }

    // Remove the synchronization barrier
    // float minFit = minFitness(fitnessValues, N);
    // float maxFit = maxFitness(fitnessValues, N);

    // Swap the order of the read and write
    float minFit = minFitness(fitnessValues, N);
    if (maxFitness(fitnessValues, N) - minFit != 0.0f) {
        normalizedValues[idx] = (fitnessValues[idx] - minFit) / (maxFitness(fitnessValues, N) - minFit);
    } else {
        normalizedValues[idx] = 0.0f;
    }
}
