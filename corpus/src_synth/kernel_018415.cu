// task: Hard Sigmoid activation (float, in-place)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input - input data to be transformed (float*, read)
// bounds: input size is positive and multiple of blockDim.x
// launch: gridDim.x * blockDim.x must equal input size

__device__ float sigmoid(float x) {
    return max(0.0f, min(1.0f, 0.25f * x + 0.5f));
}

extern "C" __global__ void kernel_entry(float* input, int size) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    input[idx] = sigmoid(input[idx]);
}
