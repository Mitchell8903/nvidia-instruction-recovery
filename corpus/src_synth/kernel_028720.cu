// task: Compute element-wise hardshrink activation for float embeddings
// injection_type: oob_read

#include <cuda_runtime.h>

// args:   input (float), output (float), lambda (float)
// bounds: input and output arrays have at least 'size' elements, lambda > 0
// launch: grid-stride loop over 'size' elements

__device__ float hardshrink(float x, float lambda) {
    return (x < -lambda) ? x : ((x > lambda) ? x : 0);
}

extern "C" __global__ void kernel_entry(const float* input, float* output, float lambda, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    output[idx] = hardshrink(input[idx], lambda); // OOB READ introduced here
}
