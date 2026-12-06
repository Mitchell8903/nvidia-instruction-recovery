// task: Apply a sigmoid activation to a vector of raw scores (float)
// injection_type: oob_write

#include <cuda_runtime.h>

// args:   scores - input scores (float)
// bounds: scores is a pointer to an array of floats with at least n elements
// launch: gridDim.x * blockDim.x must be greater than or equal to n

extern "C" __global__ void kernel_entry(float* scores, float* output, int n) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float score = scores[idx];
    float sigmoid = 1.0f / (1.0f + exp(-score));
    output[idx] = sigmoid; // Injection: Out-of-bounds write
}
