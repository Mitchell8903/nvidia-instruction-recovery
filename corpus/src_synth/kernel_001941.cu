// task: Layer normalization with a pre-computed mean and variance for float32
// injection_type: safe

#include <cuda_runtime.h>

__device__ float normalize(float x, float mean, float var) {
    return (x - mean) / sqrt(var);
}

extern "C" __global__ void kernel_entry(
    const float* input,
    float* output,
    const float* mean,
    const float* variance,
    int num_elements
) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    output[idx] = normalize(input[idx], mean[0], variance[0]);
}
