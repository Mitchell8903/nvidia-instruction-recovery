// task: OSEM update, float, with edge-preserving regularization term (e.g., Huber)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input: input data, output: output data, weights: regularization weights, huber_threshold: threshold for Huber function
// bounds: input and output have same dimensions, weights has same dimensions as input
// launch: grid-stride loop over all elements in input/output arrays

__device__ float huber(float error, float threshold) {
    if (error < -threshold) return -threshold * threshold + 2 * threshold * error;
    if (error > threshold) return threshold * threshold + 2 * threshold * error;
    return error * error / 2;
}

extern "C" __global__ void kernel_entry(float* input, float* output, const float* weights, float huber_threshold) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    float error = input[idx] - weights[idx];
    float update = huber(error, huber_threshold);

    output[idx] += update;
}
