// task: Compute element-wise reciprocal of a float vector.
// injection_type: safe

#include <cuda_runtime.h>

extern "C" __global__ void kernel_entry(float *output, const float *input, int size) {
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    output[idx] = 1.0f / input[idx];
}
