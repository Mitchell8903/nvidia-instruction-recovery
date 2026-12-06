// task: Fused desirability calculation and probability array population (float).
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   values (input float array), weights (input float array), output (output float array)
// bounds: values.size == weights.size, output.size >= values.size
// launch: 1D grid with block size that fits values.size

extern "C" __global__ void kernel_entry(float* values, float* weights, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx <= size) { // Injection here: change < to <=
        float value = values[idx];
        float weight = weights[idx];

        // Calculate desirability
        float desirability = value * weight;

        // Populate probability array
        output[idx] = desirability; // Injection here: remove out-of-bounds check

        __syncthreads();
    }
}
