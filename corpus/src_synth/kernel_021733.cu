// task: Apply mutation to neural network weights (Gaussian, float).
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   weights: input weights to be mutated, shape: [numWeights]
// bounds: numWeights > 0
// launch: gridDim.x * blockDim.x >= numWeights

extern "C" __global__ void kernel_entry(float* weights, int numWeights) {
    const long long index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index <= numWeights) { // Change from < to <= to introduce out-of-bounds read
        float weight = weights[index];
        weight += __sinf(index) * 0.1f; // Gaussian mutation
        weights[index] = weight;
    }
}
