// task: Perform a deterministic sampling selection for float fitness values.
// injection_type: oob_write

#include <cuda_runtime.h>

__device__ int selectSample(float* fitnessValues, int numSamples) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSamples) return -1;

    float minFitness = fitnessValues[0];
    int minIdx = 0;
    for (int i = 1; i < numSamples; ++i) { // Change from '<' to '<='
        if (fitnessValues[i] < minFitness) {
            minFitness = fitnessValues[i];
            minIdx = i;
        }
    }

    return minIdx;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int numSamples) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numSamples) return;

    int selectedSample = selectSample(input + idx * numSamples, numSamples);
    if (selectedSample != -1) {
        output[idx] = input[selectedSample + 1]; // Change 'selectedSample' to 'selectedSample + 1'
    }
}
