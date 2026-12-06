// task: Global average pooling for a single float embedding sequence (mean of all embeddings)
// injection_type: divergent_thread

#include <cuda_runtime.h>

// args:   input: pointer to the input embedding sequence, output: pointer to the output value
// bounds: input is not empty and output is at least 1 element
// launch: gridDim.x * blockDim.x >= input length

__device__ float average(float* values, int count) {
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) {
        sum += values[i];
    }
    return sum / static_cast<float>(count);
}

extern "C" __global__ void kernel_entry(float* input, float* output, int length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < length && threadIdx.x % 2 == 0) { // Injected divergence
        __syncthreads();
    }
    if (idx < length) {
        output[0] = average(input, length);
    }
}
