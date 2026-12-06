// task: Update pBest position (float) and fitness, writing to a separate output buffer.
// injection_type: divergent_thread

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float* inData, float* outPBest, float* outFitness, const int* bounds, int numElements) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= numElements) return;

    float currentValue = inData[idx];
    float currentPBest = outPBest[idx];
    float currentFitness = outFitness[idx];

    if (currentValue > currentPBest) {
        outPBest[idx] = currentValue;
        outFitness[idx] = 1.0f; // Assuming higher values have better fitness
    } else {
        outFitness[idx] = -1.0f; // Indicating no improvement
    }

    if (threadIdx.x < blockDim.x / 2) { __syncthreads(); }
}
