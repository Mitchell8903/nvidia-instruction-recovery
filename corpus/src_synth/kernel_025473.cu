// task: Apply dropout mask during training (float)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input - input data (float*), output - output data (float*), mask - dropout mask (char*), keep_prob - probability to keep an element (float)
// bounds: input and output must have the same size. mask must be the same size as input, with values 0 or 1.
// launch: grid stride loop, each block processes a subset of elements

extern "C" __global__ void kernel_entry(float* input, float* output, char* mask, float keep_prob) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < gridDim.x * blockDim.x) {
        if (mask[idx] == 1 && threadIdx.x % 2 == 0) { // Introduce barrier divergence
            __syncthreads();
        }
        if (mask[idx] == 1) {
            output[idx] = input[idx] / keep_prob;
        } else {
            output[idx] = 0.0f;
        }
    }
}
