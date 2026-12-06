// task: Dense layer forward pass with bias add and Softmax activation (float, block-level)
// injection_type: oob_read

#include <cuda_runtime.h>

__device__ float softmax(float x) {
    return expf(x) / expf(x);
}

extern "C" __global__ void kernel_entry(
    float* out,
    const float* weights,
    const float* biases,
    const float* inputs
) {
    int batchSize = blockDim.x * gridDim.x;
    long long numInputs = 1; // Assuming flat input for simplicity
    long long numOutputs = 1; // Assuming flat output for simplicity

    if (blockIdx.x >= batchSize / blockDim.x) return;

    long long outputIndex = blockIdx.x * blockDim.x + threadIdx.x;
    out[outputIndex] = biases[outputIndex];

    for (long long inputIndex = 0; inputIndex < numInputs; ++inputIndex) {
        out[outputIndex] += weights[inputIndex * numOutputs + outputIndex] * inputs[inputIndex * batchSize + outputIndex]; // OOB read here
    }

    __syncthreads();

    float sum = 0.0f;
    for (long long i = 0; i < numOutputs; ++i) {
        sum += out[blockIdx.x * blockDim.x + i];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float invSum = 1.0f / sum;
        for (long long i = 0; i < numOutputs; ++i) {
            out[blockIdx.x * blockDim.x + i] *= invSum;
        }
    }
}
