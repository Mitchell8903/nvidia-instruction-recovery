// task: Dense layer forward pass with texture memory weights (float)
// injection_type: waw_data_race

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(
    const float* __restrict__ input,
    const float* __restrict__ weights,
    float* __restrict__ output,
    int numInputs, 
    int numOutputs) {

    // args:   input - input data, weights - weight data, output - output data
    // bounds: numInputs > 0, numOutputs > 0
    // launch: gridDim.x * blockDim.x = numOutputs

    const int tid = threadIdx.x;
    const int row = blockIdx.x;

    if (row >= numOutputs) {
        return;
    }

    float sum = 0.0f;
    for (int i = 0; i < numInputs; ++i) {
        sum += input[tid * numInputs + i] * weights[row * numInputs + i];
    }
    output[row * blockDim.x + tid] = sum; // WAW race here
}
