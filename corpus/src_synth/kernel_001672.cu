// task: Element-wise squared difference for float32 (for loss calculations)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   target: pointer to target array of floats
//         predicted: pointer to predicted array of floats
//         output: pointer to output array of floats
//         n_elements: number of elements in arrays
// bounds: n_elements is a positive integer
// launch: gridDim.x * blockDim.x >= n_elements

extern "C" __global__ void kernel_entry(float* target, float* predicted, float* output, int n_elements) {
    long long index = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (index <= n_elements) { // Modify bounds check
        output[index] = (target[index] - predicted[index]) * (target[index] - predicted[index]);
    }
}
