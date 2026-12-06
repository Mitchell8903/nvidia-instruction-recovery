// task: Sigmoid activation function (float, in-place, fused)
// injection_type: safe

#include <cuda_runtime.h>

// args:   input - float array to apply sigmoid activation to
// bounds: input is a pointer to an array of at least 'n' elements, each of type float
// launch: grid-stride loop with 'n' threads

extern "C" __global__ void kernel_entry(float* output, const float* input, size_t n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    output[idx] = 1.0f / (1.0f + exp(-input[idx]));
}
