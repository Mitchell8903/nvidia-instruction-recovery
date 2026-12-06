// task: Gradient for element-wise reciprocal for float32
// injection_type: safe

#include <cuda_runtime.h>

__device__ float reciprocal(float x) {
    return 1.0f / x;
}

extern "C" __global__ void kernel_entry(float* input, float* output, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    output[idx] = reciprocal(input[idx]);
}
