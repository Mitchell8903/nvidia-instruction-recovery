// task: Evaluate float fitness for neural network weights on a validation set.
// injection_type: war_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* weights,   // 0: Pointer to neural network weights
    const float* input,    // 1: Pointer to validation set inputs
    float* fitness,        // 2: Pointer to output fitness scores
    int numWeights,        // 3: Number of weights in the neural network
    int numInputs,         // 4: Number of input samples in the validation set
    int batchSize          // 5: Batch size for processing
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= batchSize) return;

    float localFitness = 0.0f;
    for (int i = 0; i < numWeights; ++i) {
        localFitness += weights[i] * input[idx * numWeights + i];
    }
    // Missing __syncthreads() here
    fitness[idx] = localFitness;
}
