// task: Compute element-wise absolute value of a float vector.
// injection_type: safe

#include <cuda_runtime.h>

__device__ float absf(float x) {
    return (x >= 0.0f) ? x : -x;
}

extern "C" __global__ void kernel_entry(float *output, const float *input, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = absf(input[idx]);
    }
}
