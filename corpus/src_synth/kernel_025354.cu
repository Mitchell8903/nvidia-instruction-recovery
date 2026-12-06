// task: Update SVM bias using SGD (float, atomic)
// injection_type: raw_data_race

#include <cuda_runtime.h>

// args:   float* biases - pointer to the array of biases
// bounds: biases has at least 1 element
// launch: global size must be 1 or a multiple of the number of biases

extern "C" __global__ void kernel_entry(float* biases) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gridDim.x * blockDim.x) return;

    // Example update operation using SGD
    float old_bias = biases[idx];
    float new_bias = old_bias - 0.1f; // Hypothetical update rule

    atomicAdd(&biases[idx], new_bias - old_bias);
}
