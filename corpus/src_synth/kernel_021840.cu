// task: Evaluate neural network on a batch of inputs (float, matrix multiplication).
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args: inputs - input data, weights - weight matrix, outputs - output data, batchSize - batch size, numInputs - number of inputs per sample, numOutputs - number of outputs per sample
// bounds: 0 <= i < batchSize, 0 <= j < numInputs, 0 <= k < numOutputs
// launch: (batchSize + blockDim.x - 1) / blockDim.x, (numInputs + blockDim.y - 1) / blockDim.y

__device__ float dotProduct(float* a, float* b, int size) {
    float result = 0.0f;
    for (int i = 0; i < size; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

extern "C" __global__ void kernel_entry(float* inputs, float* weights, float* outputs, int batchSize, int numInputs, int numOutputs) {
    int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= batchSize) return;

    for (int output = 0; output < numOutputs; ++output) {
        float sum = 0.0f;
        for (int input = 0; input < numInputs; ++input) {
            sum += dotProduct(&inputs[sample * numInputs + input], &weights[input * numOutputs + output], 1);
        }
        outputs[sample * numOutputs + output] = sum; // Removed __syncthreads()
    }
}
